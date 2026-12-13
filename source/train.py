"""Fold and epoch scheduling. Batch computation lives in source.engine."""

import logging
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
from source.engine.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    RichModelSummary,
    RichProgressBar,
    direction,
)
from source.engine.checkpoint import checkpoint_state, collect_rng, load_weights, resume_checkpoint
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
        criterion = build_loss(cfg.loss, device)
        meter = hydra.utils.instantiate(cfg.metric.meter)
        progress = find_callback(callbacks, RichProgressBar) if primary else None
        if progress:
            stack.enter_context(progress.display(cfg.data.get("fold"), cfg.get("parallel", False)))
        profile = primary and options.get("profiler")
        path = cfg.get("ckpt_path")
        metrics = {}
        optimizer = scheduler = None
        epoch = global_step = 0
        dtype = amp_dtype_for(device, options.get("precision", 32))

        def record(stage, scores):
            metrics.update(
                record_metrics(stage, scores, epoch=epoch, step=global_step, loggers=loggers)
            )

            if progress:
                progress.record(stage, scores)

        def score(loader, stage):
            count = batch_count(loader, batch_limit(options, stage))
            started = perf_counter()
            scores = engine.valid_one_epoch(
                model,
                batches(loader, count, progress, stage),
                criterion,
                device,
                amp_dtype=dtype,
                meter=meter,
            )
            if profile:
                log.info("%s took %.3f s", stage, perf_counter() - started)
            return scores

        if cfg.train:
            training.enter_context(setup_stage(data, model, device, "train"))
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
            if options.get("compile"):
                model.compile()
            network = wrap_ddp(model, device, options.get("sync_batchnorm", False))
            optimizer = build_optimizer(cfg.optimizer, model)
            scheduler = build_scheduler(cfg.get("scheduler"), optimizer)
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
            }
            start, global_step, best_score = 0, 0, None
            if path:
                start, global_step, best_score = resume_checkpoint(
                    path, checkpoint=checkpoint, **checkpoint_args
                )
            summary = find_callback(callbacks, RichModelSummary)
            if summary and primary:
                summary.show(model)
            train_loader, val_loader = training_loaders(data, options.get("overfit_batches"))
            train_count = batch_count(train_loader, batch_limit(options, "train"))
            interval = options.get("val_check_interval", 1.0)
            if interval <= 0:
                raise ValueError("val_check_interval must be positive")
            if isinstance(interval, float):
                interval = max(1, int(train_count * interval))
            epoch = max(0, start - 1)

            def check_validation(*, mid_epoch):
                nonlocal best_score
                scores = score(val_loader, "val")
                value = scores[monitor]
                if best_score is None or sign * value > sign * best_score:
                    best_score = value
                record("val", {**scores, f"{monitor}_best": best_score})
                if not early or (mid_epoch and early.check_on_train_epoch_end):
                    return False
                return early.check(metrics) and epoch + 1 >= options.min_epochs

            def after_batch(step):
                nonlocal global_step, should_stop
                global_step += 1
                if step < train_count and step % interval == 0:
                    should_stop = check_validation(mid_epoch=True)
                    network.train()
                return should_stop

            epochs = 1 if fast else options.max_epochs
            for epoch in range(start, epochs):
                if progress:
                    progress.begin_epoch(epoch, epochs, optimizer.param_groups[0]["lr"])
                    previous_best = checkpoint.best_model_path if checkpoint else None
                set_loader_epoch(train_loader, epoch)
                set_loader_epoch(val_loader, epoch)
                started = perf_counter()
                should_stop = False
                validate_epoch = (epoch + 1) % options.check_val_every_n_epoch == 0
                mid_epoch = validate_epoch and interval < train_count
                scores = engine.train_one_epoch(
                    network,
                    batches(train_loader, train_count, progress, "train"),
                    criterion,
                    optimizer,
                    device,
                    scaler=scaler,
                    amp_dtype=dtype,
                    meter=meter,
                    max_grad_norm=options.get("gradient_clip_val"),
                    on_batch_end=after_batch if mid_epoch else None,
                )
                if not mid_epoch:
                    global_step += train_count
                record("train", scores)
                if validate_epoch and not should_stop:
                    should_stop = check_validation(mid_epoch=False)
                step_scheduler(scheduler, cfg.get("scheduler"), metrics, validate_epoch)
                saving = checkpoint and (validate_epoch or not checkpoint.monitor)
                rank_rng = (
                    collect_rng(device) if saving and not checkpoint.save_weights_only else None
                )
                if saving and primary:
                    checkpoint.save(
                        epoch=epoch,
                        step=global_step,
                        metrics=metrics,
                        default_root_dir=options.default_root_dir,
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
                if progress:
                    progress.end_epoch(
                        perf_counter() - started,
                        checkpoint and checkpoint.best_model_path != previous_best,
                    )
                if profile:
                    log.info("Epoch %d took %.3f s", epoch, perf_counter() - started)
                if should_stop:
                    break

            path = checkpoint.best_model_path if checkpoint else None
            if progress and path:
                progress.show_checkpoint(path)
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
                    fold=cfg.data.fold,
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
            "epoch": epoch,
            "global_step": global_step,
        }


@partial(distributed_cli, worker=train)
@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    extras(cfg)
    metrics, _ = launch(cfg, train)
    return get_metric_value(metrics, cfg.get("optimized_metric"))


if __name__ == "__main__":
    main()
