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
from grayai.callbacks import Timer
from omegaconf import DictConfig

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs import CONFIG_DIR, EXECUTION_WHITELIST, instantiate
from source import engine
from source.dataset import dataloader
from source.dataset.dataset import build_datasets
from source.dataset.io import fingerprint, freeze_manifest, resolve_folds, training_rows
from source.engine.averaging import build_average
from source.engine.callbacks import (
    TrainingEvents,
    build_checkpoint,
    build_early_stopping,
    save_training,
)
from source.engine.checkpoint import evaluation_model, prepare_checkpoint
from source.engine.engine import evaluate_oof, validate_accumulation
from source.engine.loss import build_loss
from source.engine.scheduler import build_scheduler, step_scheduler
from source.models.model import build_model
from source.utils import runtime
from source.utils.console import print_config_tree
from source.utils.logging import open_outputs, run_metadata, summarize_run, write_report


def train(config: DictConfig):
    rows = training_rows(config.data)
    folds = resolve_folds(config, rows)
    if config.ckpt_path and len(folds) != 1:
        raise ValueError("Resume requires exactly one fold")

    options = config.trainer
    validate_accumulation(options.accumulate_grad_batches)
    if options.check_val_every_n_epoch < 1:
        raise ValueError("check_val_every_n_epoch must be positive")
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
        if saving and saving.save_top_k:
            device = runtime.build_device(options) if parallel else accelerator.device
            oof_scores = evaluate_oof(config, jobs, results, rows, device)
        else:
            logging.getLogger(__name__).warning(
                "Skipping OOF because best checkpoints are disabled"
            )
    scores = summarize_run(results, root)
    scores.update(oof_scores)
    return scores, results[folds[0]] if len(folds) == 1 else {"folds": results}


def validate(model, loader, count, progress, evaluate, batch):
    items = dataloader.batches(loader, count, progress, "val")
    scores, loss, _, _ = evaluate(model, items, **batch)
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
    return split, train_loader, valid_loader, train_count, model, network, optimizer


def train_fold(
    config, rows, accelerator, *, manifest, data_hash, keep_model=False, concurrent=False
):
    settings, options = config.training, config.trainer
    device = accelerator.device
    split, train_loader, valid_loader, train_count, model, network, optimizer = build_fold(
        config, rows, accelerator, manifest
    )
    val_count = dataloader.batch_count(len(valid_loader), dataloader.batch_limit(options, "val"))
    evaluate = engine.valid_one_epoch
    if config.aggregation != "none":
        from source.engine.aggregation import validation_plan

        records = split.train_records if options.overfit_batches else split.valid_records
        evaluate, val_count = validation_plan(
            records, val_count, config.data.batch_size, config.aggregation, config.top_k
        )

    batch = {
        "criterion": build_loss(config.loss, device),
        "device": device,
        "metrics": config.metric,
        "amp_dtype": runtime.amp_dtype_for(device, options.precision),
    }
    updates = ceil(train_count / options.accumulate_grad_batches)
    scheduler = build_scheduler(config.get("scheduler"), optimizer, updates)
    average = build_average(model, optimizer, settings)
    callbacks = {} if options.fast_dev_run else config.get("callbacks") or {}
    saving = callbacks.get("model_checkpoint")
    checkpoint = build_checkpoint(saving) if saving else None
    early = build_early_stopping(callbacks.get("early_stopping"))
    run = dict(
        run_metadata(config), data_sha256=data_hash, best_model_path=None, last_model_path=None
    )
    start, step, best, make_state = prepare_checkpoint(
        config,
        checkpoint,
        run,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        average=average,
        scaler=accelerator.scaler,
        early=early,
        device=device,
        data=split.metadata,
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
            early,
            callbacks.get("early_stopping"),
            progress,
            loggers,
            options.check_finite,
            step=step,
            best=best,
        )
        save = partial(save_training, checkpoint, saving, events, make_state, accelerator)

        def on_update():
            events.step += 1
            if settings.ema:
                average.step()
            if scheduler and config.scheduler.interval == "step" and not swa_active:
                scheduler.step_update(events.step)

        def on_validation(index=None):
            mid_epoch = index is not None
            if mid_epoch and (index == train_count or index % interval):
                return False
            scores = None
            if accelerator.is_main_process:
                scores = validate(
                    evaluation_model(model, average),
                    valid_loader,
                    val_count,
                    progress,
                    evaluate,
                    batch,
                )
                network.train()
            if accelerator.use_distributed:
                scores = broadcast_object_list([scores])[0]
            stopped = events.on_validation(scores, mid_epoch=mid_epoch)
            if mid_epoch and checkpoint:
                save(mid_epoch=True)
            return stopped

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
            swa_active = settings.swa and epoch + 1 >= settings.swa_start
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
            if settings.swa and average.step(epoch):
                average.finalize(islice(train_loader, train_count), device=device)
            if should_validate and not events.stopped:
                on_validation()
            if scheduler and config.scheduler.interval == "epoch" and not swa_active:
                step_scheduler(
                    scheduler, config.scheduler, events.current, events.validated, epoch
                )
            if checkpoint:
                save()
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
