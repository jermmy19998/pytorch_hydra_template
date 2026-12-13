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
)
from source.engine.checkpoint import checkpoint_state, load_weights, resume_checkpoint
from source.engine.distributed import distributed_cli, launch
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
from source.utils.logging_utils import record_metrics
from source.utils.oof import save_oof, with_folds
from source.utils.precision import amp_dtype_for, training_flags
from source.utils.pylogger import current_rank
from source.utils.utils import batch_count, batch_limit, batches

log = logging.getLogger(__name__)


@task_wrapper
@with_folds
def train(cfg: DictConfig):
    """Train and optionally test a fresh model for each selected split."""
    if not cfg.train and cfg.test and not cfg.get("ckpt_path"):
        raise ValueError("Testing without training requires ckpt_path")
    primary = current_rank() == 0
    with ExitStack() as stack, ExitStack() as training:
        options = cfg.trainer
        device = build_device(options)
        model, data, callbacks, loggers = build_components(cfg, stack)
        progress = find_callback(callbacks, RichProgressBar) if primary else None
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

        def score(loader, stage):
            count = batch_count(loader, batch_limit(options, stage))
            started = perf_counter()
            scores = engine.valid_one_epoch(
                model,
                batches(loader, count, progress, f"{stage} {epoch}"),
                model.criterion,
                device,
                amp_dtype=dtype,
            )
            if profile:
                log.info("%s took %.3f s", stage, perf_counter() - started)
            return scores

        if cfg.train:
            training.enter_context(setup_stage(data, model, device, "train"))
            training.enter_context(
                training_flags(options.deterministic, options.get("detect_anomaly", False))
            )
            fast = options.get("fast_dev_run", False)
            early = None if fast else find_callback(callbacks, EarlyStopping)
            checkpoint = None if fast else find_callback(callbacks, ModelCheckpoint)
            network = wrap_ddp(model, device, options.get("sync_batchnorm", False))
            optimizer, scheduler = model.configure_optimizers()
            scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
            checkpoint_args = {
                "model": model,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "scaler": scaler,
                "data": data,
                "early": early,
                "device": device,
            }
            start, global_step, best_acc = 0, 0, 0.0
            if path:
                start, global_step, best_acc = resume_checkpoint(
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
                nonlocal best_acc
                scores = score(val_loader, "val")
                best_acc = max(best_acc, scores["acc"])
                record("val", {**scores, "acc_best": best_acc})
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

            for epoch in range(start, 1 if fast else options.max_epochs):
                if hasattr(train_loader.sampler, "set_epoch"):
                    train_loader.sampler.set_epoch(epoch)
                started = perf_counter()
                should_stop = False
                validate_epoch = (epoch + 1) % options.check_val_every_n_epoch == 0
                mid_epoch = validate_epoch and interval < train_count
                scores = engine.train_one_epoch(
                    network,
                    batches(train_loader, train_count, progress, f"train {epoch}"),
                    model.criterion,
                    optimizer,
                    device,
                    scaler=scaler,
                    amp_dtype=dtype,
                    max_grad_norm=options.get("gradient_clip_val"),
                    on_batch_end=after_batch if mid_epoch else None,
                )
                if not mid_epoch:
                    global_step += train_count
                record("train", scores)
                if validate_epoch and not should_stop:
                    should_stop = check_validation(mid_epoch=False)
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    if validate_epoch:
                        scheduler.step(metrics["val/loss"])
                elif scheduler:
                    scheduler.step()
                if checkpoint and primary and (validate_epoch or not checkpoint.monitor):
                    checkpoint.save(
                        epoch=epoch,
                        step=global_step,
                        metrics=metrics,
                        default_root_dir=options.default_root_dir,
                        make_state=partial(
                            checkpoint_state,
                            epoch=epoch,
                            global_step=global_step,
                            best_acc=best_acc,
                            **checkpoint_args,
                        ),
                    )
                if profile:
                    log.info("Epoch %d took %.3f s", epoch, perf_counter() - started)
                if should_stop:
                    break

            path = checkpoint.best_model_path if checkpoint else None
            if cfg.data.get("fold") is not None and primary and not fast:
                if path:
                    load_weights(model, path)
                else:
                    log.warning("No best checkpoint; computing OOF from final weights")
                accuracy = save_oof(
                    model,
                    data.data_val,
                    device,
                    fold=cfg.data.fold,
                    batch_size=data.batch_size_per_device,
                    path=Path(cfg.paths.output_dir) / "oof.csv",
                )
                record("oof", {"acc": accuracy})
            training.close()  # Restore training flags and tear down data before testing.

        if cfg.test:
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
