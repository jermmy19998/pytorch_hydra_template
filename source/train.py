"""Fold and epoch scheduling. Batch computation lives in source.engine."""

import logging
import math
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter

import hydra
import rootutils
import torch
import torch.distributed as dist
from omegaconf import DictConfig

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))
from source import engine
from source.engine.aggregation import validation_volumes, volume_metrics
from source.engine.averaging import build_average, update_swa
from source.engine.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    RichModelSummary,
    RichProgressBar,
    direction,
)
from source.engine.checkpoint import (
    checkpoint_state,
    collect_rng,
    load_weights,
    resume_checkpoint,
    resume_signature,
)
from source.engine.distributed import distributed_cli, launch
from source.engine.loss import build_loss
from source.engine.optimizer import build_optimizer
from source.engine.scheduler import build_scheduler, step_scheduler
from source.utils import extras, get_metric_value, task_wrapper
from source.utils.builders import (
    build_components,
    build_device,
    find_callback,
    setup_stage,
    training_loaders,
    world_size,
    wrap_ddp,
)
from source.utils.logging_utils import log_hyperparameters, record_metrics, run_metadata
from source.utils.oof import save_oof, with_folds
from source.utils.precision import amp_dtype_for, training_flags
from source.utils.pylogger import current_rank
from source.utils.seed import set_loader_epoch
from source.utils.snapshot import save_snapshot
from source.utils.utils import batch_count, batch_limit, batches

log = logging.getLogger(__name__)


@task_wrapper
@with_folds
def train(cfg: DictConfig):
    """Train and optionally test a fresh model for each selected split."""
    fold_training = cfg.train and cfg.data.get("fold") is not None
    export_oof = fold_training if cfg.get("oof") is None else cfg.oof
    if export_oof and not fold_training:
        raise ValueError("oof=true requires fold training, e.g. fold=all or fold=0")
    if not cfg.train and not cfg.get("ckpt_path"):
        raise ValueError("Testing without training requires ckpt_path")
    primary = current_rank() == 0
    with ExitStack() as stack, ExitStack() as training:
        options = cfg.trainer
        stack.enter_context(
            training_flags(
                options.deterministic,
                options.get("detect_anomaly", False),
                options.get("benchmark", False),
            )
        )
        device = build_device(options)
        model, data, callbacks, loggers = build_components(cfg, stack)
        evaluation_model = model
        criterion = build_loss(cfg.loss, device)
        if cfg.task == "regression" and (
            isinstance(criterion, torch.nn.CrossEntropyLoss) or cfg.metric.monitor == "val/acc"
        ):
            raise ValueError("Regression requires a regression loss and metric")
        if cfg.task == "classification" and (
            isinstance(criterion, (torch.nn.MSELoss, torch.nn.L1Loss))
            or cfg.metric.monitor in ("val/mae", "val/rmse")
        ):
            raise ValueError("Select task=regression for scalar regression losses and metrics")
        meter = hydra.utils.instantiate(cfg.metric.meter)
        progress = find_callback(callbacks, RichProgressBar) if primary else None
        if progress:
            stack.enter_context(progress.display(cfg.data.get("fold"), cfg.get("parallel", False)))
        profile = primary and options.get("profiler")
        path = cfg.get("ckpt_path")
        metrics = {}
        epoch_metrics = {}
        optimizer = scheduler = None
        epoch = global_step = 0
        dtype = amp_dtype_for(device, options.get("precision", 32))

        weak_labels = False

        def record(stage, scores):
            if weak_labels:
                scores = {key: value for key, value in scores.items() if key != "acc"}
            if options.check_finite and not all(math.isfinite(value) for value in scores.values()):
                raise FloatingPointError(f"Non-finite {stage} metrics: {scores}")
            epoch_metrics.update({f"{stage}/{key}": value for key, value in scores.items()})
            metrics.update(
                record_metrics(stage, scores, epoch=epoch, step=global_step, loggers=loggers)
            )

            if progress:
                progress.record(stage, scores)

        def score(loader, stage):
            count = batch_count(loader, batch_limit(options, stage))
            started = perf_counter()
            grouped = stage == "val" and cfg.aggregation != "none"
            scores = engine.valid_one_epoch(
                evaluation_model if stage == "val" else model,
                batches(loader, count, progress, stage),
                criterion,
                device,
                amp_dtype=dtype,
                meter=meter,
                task=cfg.task,
                return_predictions=grouped,
            )
            if grouped:
                scores, preds, _ = scores
                rows = data.data_val.records
                scores.update(
                    volume_metrics(
                        validation_volumes(
                            rows, preds, cfg.aggregation, cfg.top_k, distributed=True
                        )
                    )
                )
                if not str(rows[0].get("target", "")):
                    scores.pop("acc", None)
                if cfg.metric.monitor == "val/volume_auc" and "volume_auc" not in scores:
                    raise ValueError(
                        "Volume AUC requires both binary classes in the validation fold"
                    )
            if profile:
                log.info("%s took %.3f s", stage, perf_counter() - started)
            return scores

        if cfg.metric.monitor.startswith("val/volume_") and cfg.aggregation == "none":
            raise ValueError("Volume metrics require aggregation, e.g. aggregation=mean")
        if cfg.train:
            training.enter_context(setup_stage(data, model, device, "train"))
            if cfg.aggregation != "none":
                if (
                    cfg.task != "classification"
                    or not getattr(data.data_val, "records", None)
                    or options.get("overfit_batches")
                ):
                    raise ValueError(
                        "Volume aggregation requires a complete classification CSV validation fold"
                    )
                has_labels = {bool(str(r.get("target", ""))) for r in data.rows.values()}
                if len(has_labels) > 1:
                    raise ValueError(
                        "Provide target for every slice or leave all slice labels blank"
                    )
                weak_labels = not has_labels.pop()
                if weak_labels and not cfg.metric.monitor.startswith("val/volume_"):
                    raise ValueError("Volume-only labels require a volume monitor")
            elif getattr(data, "external", False) and not all(
                str(r.get("target", "")) for r in data.rows.values()
            ):
                raise ValueError(
                    "Missing target; use aggregation and volume_target for weak supervision"
                )
        if primary:
            run = run_metadata(cfg)
            if cfg.train and not options.get("fast_dev_run"):
                run.update(save_snapshot(cfg, data, device, world_size()))
            if loggers:
                log_hyperparameters(cfg, model, loggers, run)
            log.info("Run: %s", run["run_name"])

        if cfg.train:
            fast = options.get("fast_dev_run", False)
            early = None if fast else find_callback(callbacks, EarlyStopping)
            checkpoint = None if fast else find_callback(callbacks, ModelCheckpoint)
            network = wrap_ddp(model, device, options.get("sync_batchnorm", False))
            train_loader, val_loader = training_loaders(data, options.get("overfit_batches"))
            train_count = batch_count(train_loader, batch_limit(options, "train"))
            accumulation = options.accumulate_grad_batches
            if type(accumulation) is not int or accumulation < 1:
                raise ValueError("accumulate_grad_batches must be a positive integer")
            if options.check_val_every_n_epoch < 1 or train_count < 1:
                raise ValueError("Training and validation intervals must be positive")
            average = build_average(model, cfg)
            ema = average if cfg.ema else None
            if options.compile:
                model.compile()
            optimizer = build_optimizer(cfg.optimizer, model)
            scheduler = build_scheduler(
                cfg.get("scheduler"), optimizer, math.ceil(train_count / accumulation)
            )
            step_updates = scheduler is not None and cfg.scheduler.get("interval") == "step"
            monitor = cfg.metric.monitor.removeprefix("val/")
            sign = direction(cfg.metric.mode)
            scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
            checkpoint_args = {
                "model": model,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "scaler": scaler,
                "data": data,
                "early": early,
                "monitor": cfg.metric.monitor,
                "mode": cfg.metric.mode,
                "device": device,
                "average": average,
                "signature": resume_signature(cfg, world_size()),
            }
            start, global_step, best_score = 0, 0, None
            if path:
                start, global_step, best_score = resume_checkpoint(
                    path, checkpoint=checkpoint, strict=cfg.strict_resume, **checkpoint_args
                )
            if average is not None and average.n_averaged.item():
                evaluation_model = average.module
            summary = find_callback(callbacks, RichModelSummary)
            if summary and primary:
                summary.show(model)
            interval = options.get("val_check_interval", 1.0)
            if isinstance(interval, float) and interval > 1:
                raise ValueError("Fractional val_check_interval must be in (0,1]")
            if interval <= 0:
                raise ValueError("val_check_interval must be positive")
            if isinstance(interval, float):
                interval = max(1, int(train_count * interval))
            epoch = max(0, start - 1)

            def save_checkpoint(*, mid_epoch=False):
                if not checkpoint:
                    return
                rank_rng = (
                    collect_rng(device)
                    if not mid_epoch and not checkpoint.save_weights_only
                    else None
                )
                if primary:
                    checkpoint.save(
                        epoch=epoch,
                        step=global_step,
                        metrics=epoch_metrics,
                        default_root_dir=options.default_root_dir,
                        validated=validate_epoch,
                        mid_epoch=mid_epoch,
                        make_state=partial(
                            checkpoint_state,
                            epoch=epoch,
                            global_step=global_step,
                            best_score=best_score,
                            run=run,
                            rank_rng=rank_rng,
                            **checkpoint_args,
                        ),
                    )

            def check_validation(*, mid_epoch):
                nonlocal best_score
                scores = score(val_loader, "val")
                value = scores[monitor]
                if best_score is None or sign * value > sign * best_score:
                    best_score = value
                record("val", {**scores, f"{monitor}_best": best_score})
                if mid_epoch:
                    save_checkpoint(mid_epoch=True)
                if not early or (mid_epoch and early.check_on_train_epoch_end):
                    return False
                return early.check(metrics) and epoch + 1 >= options.min_epochs

            def after_update():
                nonlocal global_step
                global_step += 1
                if ema is not None:
                    ema.update_parameters(model)
                if step_updates:
                    scheduler.step_update(global_step)

            def after_batch(step):
                nonlocal should_stop
                if step < train_count and step % interval == 0:
                    should_stop = check_validation(mid_epoch=True)
                    network.train()
                return should_stop

            epochs = 1 if fast else options.max_epochs
            for epoch in range(start, epochs):
                epoch_metrics.clear()
                if progress:
                    progress.begin_epoch(epoch, epochs, optimizer.param_groups[0]["lr"])
                    previous_best = checkpoint.improvements if checkpoint else 0
                set_loader_epoch(train_loader, epoch)
                set_loader_epoch(val_loader, epoch)
                started = perf_counter()
                should_stop = False
                validate_epoch = (epoch + 1) % options.check_val_every_n_epoch == 0
                mid_epoch = validate_epoch and interval < train_count
                if mid_epoch and interval % accumulation:
                    raise ValueError("val_check_interval must align with accumulation windows")
                scores = engine.train_one_epoch(
                    network,
                    batches(train_loader, train_count, progress, "train"),
                    criterion,
                    optimizer,
                    device,
                    scaler=scaler,
                    amp_dtype=dtype,
                    meter=meter,
                    task=cfg.task,
                    check_finite=options.check_finite,
                    accumulate_grad_batches=accumulation,
                    on_update=after_update,
                    max_grad_norm=options.get("gradient_clip_val"),
                    on_batch_end=after_batch if mid_epoch else None,
                )
                if cfg.swa and epoch + 1 >= cfg.swa_start and not should_stop:
                    update_swa(average, model, train_loader, train_count, device)
                    evaluation_model = average.module
                record("train", scores)
                if validate_epoch and not should_stop:
                    should_stop = check_validation(mid_epoch=False)
                step_scheduler(scheduler, cfg.get("scheduler"), metrics, validate_epoch, epoch)
                save_checkpoint()
                if progress:
                    progress.end_epoch(
                        perf_counter() - started,
                        checkpoint and checkpoint.improvements > previous_best,
                    )
                if profile:
                    log.info("Epoch %d took %.3f s", epoch, perf_counter() - started)
                if should_stop:
                    break

            path = checkpoint.best_model_path if checkpoint else None
            if progress and path:
                progress.show_checkpoint(path)
            fallback_path = None
            if not path and checkpoint and checkpoint.save_last and primary:
                folder = Path(checkpoint.dirpath or Path(options.default_root_dir) / "checkpoints")
                last = folder / "last.ckpt"
                if last.is_file():
                    fallback_path = str(last.resolve())
            if not path and evaluation_model is not model:
                model.load_state_dict(evaluation_model.state_dict())
            if export_oof and primary and not fast:
                if path:
                    load_weights(model, path)
                else:
                    log.warning("No best checkpoint; computing OOF from final weights")
                oof_scores = save_oof(
                    model,
                    data.data_val,
                    device,
                    criterion=criterion,
                    meter=meter,
                    amp_dtype=dtype,
                    task=cfg.task,
                    loader=data.oof_dataloader() if hasattr(data, "oof_dataloader") else None,
                    fold=cfg.data.fold,
                    aggregation=cfg.aggregation,
                    top_k=cfg.top_k,
                    batch_size=data.batch_size_per_device,
                    path=Path(cfg.paths.output_dir) / "oof.csv",
                )
                record("oof", oof_scores)
            training.close()  # Tear down training data before testing.

        if not fold_training:
            if world_size() > 1:
                paths = [path]
                dist.broadcast_object_list(paths, src=0)
                path = paths[0]
            with setup_stage(data, model, device, "test"):
                if path:
                    state = load_weights(model, path)
                    if "fold" in state.get("data", {}):
                        data.load_state_dict(state["data"])
                    del state
                if getattr(data, "external", False):
                    record("val", score(data.val_dataloader(), "val"))
                else:
                    record("test", score(data.test_dataloader(), "test"))
        return metrics, {
            "cfg": cfg,
            "model": model,
            "datamodule": data,
            "callbacks": callbacks,
            "logger": loggers,
            "device": device,
            "criterion": criterion,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "best_model_path": path,
            "inference_path": (path or fallback_path) if cfg.train else path,
            "epoch": epoch,
            "global_step": global_step,
        }


@partial(distributed_cli, worker=train)
@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    if cfg.output_policy not in ("error", "overwrite"):
        raise ValueError("output_policy must be error or overwrite")
    if cfg.output_policy == "error":
        root = Path(cfg.paths.output_dir)
        for pattern in (
            "run.json",
            "fold_*/run.json",
            "checkpoints/*.ckpt",
            "fold_*/checkpoints/*.ckpt",
            "checkpoints.json",
            "fold.csv",
            "fold_*/fold.csv",
            "evaluation.json",
            "oof.csv",
            "csv/metrics.csv",
            "repro/*.zip",
            "fold_*/repro/*.zip",
        ):
            if next(root.glob(pattern), None):
                raise FileExistsError(
                    f"Existing experiment: {root}. Use a new hydra.run.dir or output_policy=overwrite"
                )
    extras(cfg)
    metrics, _ = launch(cfg, train)
    return get_metric_value(metrics, cfg.get("optimized_metric"))


if __name__ == "__main__":
    main()
