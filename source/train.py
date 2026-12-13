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
from source.config import CONFIG_DIR
from source.dataset.components.folds import selected_folds
from source.dataset.components.manifest import freeze_manifest, training_rows
from source.dataset.dataset import build_datasets
from source.dataset.loader import build_loaders, oof_loader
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
from source.engine.tasks import validate_task
from source.oof import aggregate_folds, save_oof
from source.utils import extras, get_metric_value, parallel, task_wrapper
from source.utils.config import batch_count, batch_limit, batches
from source.utils.factory import (
    build_components,
    build_device,
    find_callback,
    world_size,
    wrap_ddp,
)
from source.utils.logging import current_rank, log_hyperparameters, record_metrics, run_metadata
from source.utils.precision import amp_dtype_for, training_flags
from source.utils.seed import set_loader_epoch
from source.utils.snapshot import save_snapshot

log = logging.getLogger(__name__)


@task_wrapper
def train(cfg: DictConfig):
    """Freeze one CSV, schedule independent folds, then merge the requested OOF rows."""
    if any(key in cfg for key in ("train", "test")):
        raise ValueError("Use inference.py for prediction; train and test switches were removed")
    if type(cfg.oof) is not bool:
        raise ValueError("oof must be true or false")
    validate_task(cfg)
    rows = training_rows(cfg.data)
    folds = selected_folds(cfg, rows)
    devices = parallel.fold_devices(cfg, folds) if cfg.parallel else []
    primary = current_rank() == 0
    root = Path(cfg.paths.output_dir)
    frozen = root / "fold.csv"
    if primary:
        freeze_manifest(cfg, rows, folds, root)
    jobs = []
    for fold in folds:
        job = cfg.copy()
        job.fold = fold
        job.data.fold_csv = str(frozen.resolve())
        job.data.columns = job.data.image_root = None
        if devices:
            job.trainer.accelerator = "gpu"
        folder = root / f"fold_{fold}"
        job.paths.output_dir = str(folder)
        jobs.append(job)
    if dist.is_initialized():
        dist.barrier()
    outputs = parallel.parallel_folds(jobs, devices) if len(devices) > 1 else None
    files, results = {}, {}
    for index, job in enumerate(jobs):
        if outputs is None:
            metrics, objects = train_split(job, rows)
            path = objects["inference_path"]
            if len(jobs) > 1:
                del objects
        else:
            metrics, path = outputs[index]
        results[job.fold] = {"metrics": metrics, "best_model_path": path}
        if any(k.startswith("oof/") for k in metrics):
            files[job.fold] = Path(job.paths.output_dir) / "oof.csv"
    if primary:
        metrics = aggregate_folds(
            results,
            files,
            root,
            cfg.metric.monitor,
            rows,
            cfg.aggregation,
            cfg.top_k,
        )
    return metrics, objects if len(jobs) == 1 else {"cfg": cfg, "folds": results}


def train_split(cfg: DictConfig, rows=None):
    """Train a fresh model on one CSV split."""
    primary = current_rank() == 0
    with ExitStack() as stack:
        options = cfg.trainer
        stack.enter_context(
            training_flags(
                options.deterministic,
                options.get("detect_anomaly", False),
                options.get("benchmark", False),
            )
        )
        device = build_device(options)
        model, callbacks, loggers = build_components(cfg, stack)
        data = build_datasets(cfg.data, cfg.fold, rows)
        model.to(device)
        evaluation_model = model
        criterion = build_loss(cfg.loss, device)
        meter = hydra.utils.instantiate(cfg.metric.meter)
        progress = find_callback(callbacks, RichProgressBar) if primary else None
        if progress:
            stack.enter_context(progress.display(cfg.fold, cfg.get("parallel", False)))
        profile = primary and options.get("profiler")
        path = cfg.get("ckpt_path")
        metrics = {}
        epoch_metrics = {}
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

        def score(loader):
            stage = "val"
            count = batch_count(loader, batch_limit(options, stage))
            started = perf_counter()
            grouped = cfg.aggregation != "none"
            scores = engine.valid_one_epoch(
                evaluation_model,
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
                rows = data.valid.records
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
        if cfg.aggregation != "none":
            if (
                cfg.task != "classification"
                or not data.valid.records
                or options.get("overfit_batches")
            ):
                raise ValueError(
                    "Volume aggregation requires a complete classification CSV validation fold"
                )
            has_labels = {bool(str(r.get("target", ""))) for r in data.rows.values()}
            if len(has_labels) > 1:
                raise ValueError("Provide target for every slice or leave all slice labels blank")
            weak_labels = not has_labels.pop()
            if weak_labels and not cfg.metric.monitor.startswith("val/volume_"):
                raise ValueError("Volume-only labels require a volume monitor")
        elif (
            cfg.task in ("classification", "regression")
            and data.external
            and not all(str(r.get("target", "")) for r in data.rows.values())
        ):
            raise ValueError(
                "Missing target; use aggregation and volume_target for weak supervision"
            )
        if primary:
            run = run_metadata(cfg)
            if not options.get("fast_dev_run"):
                run.update(save_snapshot(cfg, data, device, world_size()))
            if loggers:
                log_hyperparameters(cfg, model, loggers, run)
            log.info("Run: %s", run["run_name"])

        fast = options.get("fast_dev_run", False)
        early = None if fast else find_callback(callbacks, EarlyStopping)
        checkpoint = None if fast else find_callback(callbacks, ModelCheckpoint)
        network = wrap_ddp(model, device, options.get("sync_batchnorm", False))
        train_loader, val_loader = build_loaders(
            cfg.data,
            data,
            rank=current_rank(),
            world_size=world_size(),
            overfit=options.get("overfit_batches"),
        )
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
                collect_rng(device) if not mid_epoch and not checkpoint.save_weights_only else None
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
            scores = score(val_loader)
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
        if cfg.oof and primary and not fast:
            if path:
                load_weights(model, path)
            else:
                log.warning("No best checkpoint; computing OOF from final weights")
            oof_scores = save_oof(
                model,
                oof_loader(cfg.data, data, train_loader.batch_size),
                device,
                criterion=criterion,
                meter=meter,
                amp_dtype=dtype,
                task=cfg.task,
                fold=cfg.fold,
                aggregation=cfg.aggregation,
                top_k=cfg.top_k,
                path=Path(cfg.paths.output_dir) / "oof.csv",
            )
            record("oof", oof_scores)
        return metrics, {
            "cfg": cfg,
            "model": model,
            "split": data,
            "callbacks": callbacks,
            "logger": loggers,
            "device": device,
            "criterion": criterion,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "best_model_path": path,
            "inference_path": path or fallback_path,
            "epoch": epoch,
            "global_step": global_step,
        }


@partial(distributed_cli, worker=train)
@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="train.yaml")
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
