"""Hydra entry point and native PyTorch training loop."""

import logging
import sys
from contextlib import ExitStack
from functools import partial
from itertools import islice
from math import ceil
from pathlib import Path

import hydra
import torch
from accelerate.utils import broadcast_object_list, set_seed
from grayai.callbacks import EMA, SWA, Timer
from grayai.utils import resume_training
from omegaconf import DictConfig

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs import CONFIG_DIR, EXECUTION_WHITELIST, instantiate
from source import engine
from source.dataset import dataloader
from source.dataset.dataset import build_datasets
from source.dataset.io import fingerprint, freeze_manifest, resolve_folds, training_rows
from source.engine.callbacks import TrainingEvents
from source.engine.engine import evaluate_oof, validate_accumulation
from source.engine.loss import build_loss
from source.engine.scheduler import build_scheduler, step_scheduler
from source.models.model import build_model
from source.utils import runtime
from source.utils.console import print_config_tree
from source.utils.logging import open_outputs, run_metadata, summarize_run, write_report


def train(config: DictConfig):
    settings, options = config.training, config.trainer
    if settings.ema and settings.swa:
        raise ValueError("Choose ema=true or swa=true, not both")
    if settings.swa and not 1 <= settings.swa_start <= settings.epochs:
        raise ValueError("swa_start is a one-based epoch in the training range")
    validate_accumulation(options.accumulate_grad_batches)
    if options.check_val_every_n_epoch < 1:
        raise ValueError("check_val_every_n_epoch must be positive")

    rows = training_rows(config.data)
    folds = resolve_folds(config, rows)
    if config.ckpt_path and len(folds) != 1:
        raise ValueError("Resume requires exactly one fold")

    parallel = runtime.parallel_devices(options, folds)
    accelerator = None if parallel else runtime.build_accelerator(options)
    root = Path(config.paths.output_dir)
    manifest = data_hash = None
    if parallel or accelerator.is_main_process:
        runtime.check_output(config)
        manifest = freeze_manifest(config, rows, folds, root)
        data_hash = fingerprint(rows, manifest) if config.hash_files else manifest
        print_config_tree(config, resolve=True, save_to_file=True)

    if not parallel and accelerator.use_distributed:
        manifest, data_hash = broadcast_object_list([manifest, data_hash])
    jobs = []
    for fold in folds:
        job = config.copy()
        job.training.fold = fold
        job.paths.output_dir = str(root / f"fold_{fold}")
        jobs.append(job)

    worker = partial(train_fold, manifest=manifest, data_hash=data_hash)
    if parallel:
        results = runtime.parallel_folds(parallel, jobs, rows, worker)
    else:
        results = {}
        for job in jobs:
            results[job.training.fold] = worker(job, rows, accelerator, keep_model=len(folds) == 1)
            accelerator.free_memory()
        if not accelerator.is_main_process:
            return {}, {}

    oof_scores = {}
    if config.oof and not options.fast_dev_run:
        saving = (config.get("callbacks") or {}).get("model_checkpoint")
        if saving:
            device = runtime.build_device(options) if parallel else accelerator.device
            oof_scores = evaluate_oof(config, jobs, results, rows, device)
        else:
            logging.getLogger(__name__).warning(
                "Skipping OOF because best checkpoints are disabled"
            )
    scores = summarize_run(results, root)
    scores.update(oof_scores)
    return scores, results[folds[0]] if len(folds) == 1 else {"folds": results}


def validate(model, loader, count, progress, batch):
    items = dataloader.batches(loader, count, progress, "val")
    scores, loss, _, _ = engine.valid_one_epoch(model, items, **batch)
    return {"loss": loss, **scores}


def build_fold(config, rows, accelerator, manifest):
    """Initialize fresh datasets, weights and optimizer for this fold."""
    settings, options = config.training, config.trainer
    device = accelerator.device
    if settings.seed is not None:
        set_seed(settings.seed)
    split = build_datasets(config.data, settings.fold, rows, manifest_hash=manifest)
    train_loader, valid_loader = dataloader.build_loaders(
        config.data, split, seed=settings.seed, overfit=options.overfit_batches
    )
    model = build_model(config.model, restore=bool(config.ckpt_path)).to(device)
    optimizer = instantiate(config.optimizer, params=model.parameters())
    network = torch.compile(model) if options.compile else model
    network, optimizer, train_loader = accelerator.prepare(network, optimizer, train_loader)
    train_count = dataloader.batch_count(
        len(train_loader), dataloader.batch_limit(options, "train")
    )
    updates = ceil(train_count / options.accumulate_grad_batches)
    scheduler = build_scheduler(config.get("scheduler"), optimizer, updates)
    ema = EMA(model, decay=settings.ema_decay) if settings.ema else None
    swa = None
    if settings.swa:
        swa = SWA(
            model,
            optimizer,
            start_epoch=settings.swa_start - 1,
            swa_lr=settings.swa_lr,
            anneal_epochs=settings.swa_anneal_epochs,
        )
    components = {
        "model": model,
        "optimizer": optimizer,
        # timm's Plateau wrapper omits the patience and cooldown counters.
        "scheduler": getattr(scheduler, "lr_scheduler", scheduler),
        "scaler": accelerator.scaler,
        "ema_model": ema,
        "swa_model": swa,
    }
    return split, train_loader, valid_loader, train_count, network, scheduler, components


def train_fold(
    config, rows, accelerator, *, manifest, data_hash, keep_model=False, concurrent=False
):
    settings, options = config.training, config.trainer
    device = accelerator.device
    split, train_loader, valid_loader, train_count, network, scheduler, components = build_fold(
        config, rows, accelerator, manifest
    )
    model, optimizer = components["model"], components["optimizer"]
    ema, swa = components["ema_model"], components["swa_model"]
    val_count = dataloader.batch_count(len(valid_loader), dataloader.batch_limit(options, "val"))

    batch = {
        "criterion": build_loss(config.loss, device),
        "device": device,
        "metrics": config.metric,
        "amp_dtype": runtime.amp_dtype_for(device, options.precision),
    }
    callbacks = {} if options.fast_dev_run else instantiate(config.get("callbacks")) or {}
    checkpoint = callbacks.get("model_checkpoint")
    run = dict(
        run_metadata(config), data_sha256=data_hash, best_model_path=None, last_model_path=None
    )
    with ExitStack() as stack:
        if options.detect_anomaly:
            stack.enter_context(torch.autograd.detect_anomaly())
        progress, loggers = None, []
        if accelerator.is_main_process:
            progress, loggers = open_outputs(config, model, run, stack, concurrent)
        events = TrainingEvents(
            config.metric.monitor,
            config.metric.mode,
            callbacks.get("early_stopping"),
            progress,
            loggers,
            options.check_finite,
        )
        start = 0
        if config.ckpt_path:
            path = Path(config.ckpt_path)
            if path.suffix != ".ckpt":
                raise ValueError("Training resume requires a .ckpt file")
            horizon = getattr(scheduler, "t_initial", None)
            start = resume_training(source=path, checkpoint=checkpoint, **components)
            events.step = start * ceil(train_count / options.accumulate_grad_batches)
            if horizon is not None and scheduler.t_initial != horizon:
                scheduler.t_initial = horizon
                if swa is None or swa.swa_model is None:
                    if scheduler.t_in_epochs:
                        scheduler.step(start)
                    else:
                        scheduler.step_update(events.step)
            if checkpoint:
                best = path if checkpoint.best_epoch == start - 1 else path.with_name("best.ckpt")
                if best.is_file():
                    events.best = checkpoint.best_score
                    run.update(
                        best_model_path=str(best.resolve()),
                        best_score=events.best,
                        best_epoch=checkpoint.best_epoch,
                    )
                else:
                    logging.getLogger(__name__).warning(
                        "Missing %s. Ranking resumed epochs only.", best
                    )
                    checkpoint = instantiate(config.callbacks.model_checkpoint)

        validation_model = ema.finalize() if ema is not None else model
        if swa is not None and swa.swa_model is not None:
            validation_model = swa.swa_model.module

        def on_update():
            events.step += 1
            if ema is not None:
                ema.step()
            if scheduler and config.scheduler.interval == "step" and not swa_active:
                scheduler.step_update(events.step)

        def on_validation(index=None):
            mid_epoch = index is not None
            if mid_epoch and (index == train_count or index % interval):
                return
            scores = None
            if accelerator.is_main_process:
                scores = validate(validation_model, valid_loader, val_count, progress, batch)
                network.train()
            if accelerator.use_distributed:
                scores = broadcast_object_list([scores])[0]
            events.record("val", scores, mid_epoch=mid_epoch)

        epochs = 1 if options.fast_dev_run else settings.epochs
        interval = dataloader.batch_count(train_count, options.val_check_interval)
        timer = Timer()
        for epoch in range(start, epochs):
            timer.start()
            previous = events.best
            events.begin(epoch, epochs, optimizer.param_groups[0]["lr"])
            dataloader.set_loader_epoch(train_loader, epoch, seed=settings.seed)
            dataloader.set_loader_epoch(valid_loader, epoch)
            should_validate = (
                options.fast_dev_run or (epoch + 1) % options.check_val_every_n_epoch == 0
            )
            swa_active = swa is not None and epoch >= swa.start_epoch
            items = dataloader.batches(train_loader, train_count, progress, "train")
            scores, loss, _, _ = engine.train_one_epoch(
                network,
                items,
                optimizer=optimizer,
                accelerator=accelerator,
                max_grad_norm=options.gradient_clip_val,
                check_finite=options.check_finite,
                on_update=on_update,
                on_batch_end=on_validation if should_validate and interval < train_count else None,
                **batch,
            )
            events.record("train", {"loss": loss, **scores})
            if swa is not None and swa.step(epoch):
                validation_model = swa.finalize(islice(train_loader, train_count), device=device)
            if should_validate:
                on_validation()
            if scheduler and config.scheduler.interval == "epoch" and not swa_active:
                step_scheduler(scheduler, config.scheduler, events.current, should_validate, epoch)
            if checkpoint and should_validate and accelerator.is_main_process:
                weights = (
                    components if checkpoint.format == "ckpt" else {"model": validation_model}
                )
                paths = checkpoint.save(
                    epoch=epoch, score=events.current[events.monitor], **weights
                )
                run["last_model_path"] = str(paths["last"])
                if "best" in paths:
                    run.update(
                        best_model_path=str(paths["best"]),
                        best_score=checkpoint.best_score,
                        best_epoch=checkpoint.best_epoch,
                    )
            elapsed = timer.stop()
            if progress:
                progress.end_epoch(elapsed, events.best != previous)
                if options.log_epoch_time:
                    logging.getLogger(__name__).info("Epoch %d took %.2fs", epoch + 1, elapsed)
            if events.stopped:
                break

        if not accelerator.is_main_process:
            return {}
        path = run["best_model_path"] or run["last_model_path"]
        if progress and run["best_model_path"]:
            progress.show_checkpoint(run["best_model_path"])
        result = dict(
            run,
            epoch=events.epoch,
            global_step=events.step,
            inference_path=path,
            metrics=events.metrics,
        )
        if keep_model:
            result.update(
                cfg=config,
                model=model,
                scheduler=scheduler,
                split=split,
                criterion=batch["criterion"],
            )
        write_report(Path(run["output_dir"]) / "run.json", run)
        return result


@hydra.main(
    config_path=str(CONFIG_DIR), config_name="train", execution_whitelist=EXECUTION_WHITELIST
)
def main(config: DictConfig):
    train(config)


main = runtime.training_cli(main)

if __name__ == "__main__":
    main()
