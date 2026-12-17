"""Hydra entry point and native PyTorch training loop."""

import logging
import sys
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import hydra
import torch
from accelerate.utils import set_seed
from grayai.callbacks import Timer
from omegaconf import DictConfig, open_dict

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs import CONFIG_DIR, EXECUTION_WHITELIST, instantiate
from source import engine
from source.dataset import dataloader
from source.dataset.dataset import build_datasets
from source.dataset.io import fingerprint, freeze_manifest, resolve_folds, training_rows
from source.engine.averaging import build_average, update_swa
from source.engine.callbacks import TrainingEvents
from source.engine.checkpoint import evaluation_model, prepare_checkpoint
from source.engine.engine import validate_accumulation
from source.engine.loss import build_loss
from source.engine.scheduler import build_scheduler, step_scheduler
from source.models.model import build_model
from source.utils import runtime
from source.utils.console import print_config_tree
from source.utils.logging import open_outputs, run_metadata, summarize_run


def train(config: DictConfig):
    """Select the folds once and report only results from this invocation."""
    rows = training_rows(config.data)
    folds = resolve_folds(config, rows)
    if config.ckpt_path and len(folds) != 1:
        raise ValueError("Resume requires exactly one fold")

    runtime.check_output(config)
    root = Path(config.paths.output_dir)
    manifest_hash = freeze_manifest(config, rows, folds, root)
    data_hash = fingerprint(rows, manifest_hash) if config.hash_files else manifest_hash
    print_config_tree(config, resolve=True, save_to_file=True)

    jobs = []
    for fold in folds:
        job = config.copy()
        job.training.fold = fold
        with open_dict(job):
            job.fold_sha256 = manifest_hash
            job.data_sha256 = data_hash
        job.paths.output_dir = str(root / f"fold_{fold}")
        jobs.append(job)

    results = runtime.run_folds(jobs, rows, train_fold)

    scores = summarize_run(results, root)
    if config.oof and not config.trainer.fast_dev_run:
        from source.engine.oof import summarize_oof

        scores.update(
            summarize_oof(
                results,
                rows,
                root,
                config.metric.monitor,
                config.aggregation,
                config.top_k,
                config.metric,
            )
        )
    objects = results[folds[0]] if len(folds) == 1 else {"folds": results}
    return scores, objects


def train_fold(config, rows, accelerator, stack, *, concurrent=False, return_objects=True):
    """Train one split, then score its full held-out set when requested."""
    fold = setup_fold(config, rows, accelerator, stack, concurrent=concurrent)
    fit(config, fold, accelerator)

    primary = accelerator.is_main_process
    events = fold.events
    checkpoint, progress = fold.checkpoint, events.progress
    path = checkpoint.inference_path() if checkpoint and primary else None
    if progress and path:
        progress.show_checkpoint(path)

    oof_path = None
    if config.oof and not config.trainer.fast_dev_run and primary:
        from source.engine.oof import generate_oof

        model = evaluation_model(fold.model, fold.average)
        scores, oof_path = generate_oof(
            model,
            dataloader.build_loader(fold.split.valid, config.data),
            fold.split.valid_records,
            weights=path,
            restore=return_objects and model is fold.model,
            fold=config.training.fold,
            output_dir=config.paths.output_dir,
            aggregation=config.aggregation,
            top_k=config.top_k,
            **fold.batch_options,
        )
        events.record("oof", scores)

    result = {
        "metrics": events.metrics,
        "best_model_path": checkpoint.best_model_path if checkpoint else None,
        "inference_path": path,
        "oof_path": oof_path,
    }
    if return_objects:
        result.update(
            cfg=config,
            model=fold.model,
            scheduler=fold.scheduler,
            criterion=fold.batch_options["criterion"],
            split=fold.split,
            global_step=events.step,
        )
    return result


def setup_fold(config, rows, accelerator, stack, *, concurrent=False):
    """Build fresh training components and resume this fold if requested."""
    training, options = config.training, config.trainer
    accumulation = options.accumulate_grad_batches
    validate_accumulation(accumulation)
    device = accelerator.device
    if config.data.batch_size % accelerator.num_processes:
        raise ValueError("Global batch size must be divisible by the number of processes")
    if training.seed is not None:
        set_seed(training.seed)

    split = build_datasets(config.data, training.fold, rows, manifest_hash=config.fold_sha256)
    fold = SimpleNamespace(split=split, device=device)
    fold.train_loader, fold.valid_loader = dataloader.build_loaders(
        config.data, split, seed=training.seed, overfit=options.overfit_batches
    )

    model = build_model(config.model, restore=bool(config.ckpt_path)).to(device)
    fold.model = model
    fold.average = build_average(model, training)
    params = (p for p in model.parameters() if p.requires_grad)
    optimizer = instantiate(config.optimizer, params=params)
    fold.training_model, fold.optimizer, fold.train_loader = accelerator.prepare(
        torch.compile(model) if options.compile else model, optimizer, fold.train_loader
    )

    fold.train_batches = dataloader.batch_count(
        len(fold.train_loader), dataloader.batch_limit(options, "train")
    )
    fold.val_batches = dataloader.batch_count(
        len(fold.valid_loader), dataloader.batch_limit(options, "val")
    )
    fold.validate_epoch = engine.valid_one_epoch
    if config.aggregation != "none":
        from source.engine.aggregation import validation_plan

        records = split.train_records if options.overfit_batches else split.valid_records
        fold.validate_epoch, fold.val_batches = validation_plan(
            records, fold.val_batches, config.data.batch_size, config.aggregation, config.top_k
        )
    if not len(fold.train_loader):
        raise ValueError("Empty training loader. Check data.batch_size and data.loader.drop_last")
    updates_per_epoch = ceil(fold.train_batches / accumulation)
    fold.scheduler = build_scheduler(config.get("scheduler"), optimizer, updates_per_epoch)
    fold.batch_options = {
        "device": device,
        "criterion": build_loss(config.loss, device),
        "metrics": config.metric,
        "amp_dtype": runtime.amp_dtype_for(device, options.precision),
    }

    callbacks = config.get("callbacks") or {}
    early = instantiate(callbacks.get("early_stopping"))
    fold.checkpoint = (
        None if options.fast_dev_run else instantiate(callbacks.get("model_checkpoint"))
    )
    run = run_metadata(config)
    run["data_sha256"] = config.data_sha256
    progress, loggers = None, []
    if accelerator.is_main_process:
        progress, loggers = open_outputs(config, fold, run, stack, concurrent, accelerator)

    fold.start_epoch, step, best, fold.make_state = prepare_checkpoint(
        config,
        fold.checkpoint,
        run,
        accelerator=accelerator,
        model=model,
        optimizer=fold.optimizer,
        scheduler=fold.scheduler,
        # Keep the existing AveragedModel checkpoint layout for both EMA and SWA.
        average=fold.average.ema_model if training.ema else fold.average,
        scaler=accelerator.scaler,
        early=early,
        device=device,
        data=split.metadata,
    )
    fold.events = TrainingEvents(
        monitor=config.metric.monitor,
        mode=config.metric.mode,
        early=early,
        progress=progress,
        loggers=loggers,
        check_finite=options.check_finite,
        step=step,
        best=best,
    )
    return fold


def fit(config, fold, accelerator):
    """Run the epoch loop, validating and saving at the configured intervals."""
    options, events = config.trainer, fold.events
    checkpoint, progress = fold.checkpoint, events.progress
    training = config.training
    epochs = 1 if options.fast_dev_run else training.epochs
    if epochs <= fold.start_epoch or options.check_val_every_n_epoch < 1:
        raise ValueError("Check epochs and trainer.check_val_every_n_epoch")

    timer = Timer()
    for epoch in range(fold.start_epoch, epochs):
        timer.start()
        previous = checkpoint.improvements if checkpoint else 0
        events.begin(epoch, epochs, fold.optimizer.param_groups[0]["lr"])
        dataloader.set_loader_epoch(fold.train_loader, epoch, seed=training.seed)
        validate_this_epoch = (
            options.fast_dev_run or (epoch + 1) % options.check_val_every_n_epoch == 0
        )

        scores = _train_epoch(config, fold, accelerator, validate_this_epoch)
        events.record("train", scores)
        if training.swa and epoch + 1 >= training.swa_start:
            update_swa(
                fold.average,
                fold.model,
                fold.train_loader,
                fold.train_batches,
                fold.device,
            )

        if validate_this_epoch and not events.stopped:
            scores = validate(config, fold, accelerator)
            events.on_validation(scores, mid_epoch=False)
        if fold.scheduler and fold.scheduler.t_in_epochs:
            step_scheduler(
                fold.scheduler, config.scheduler, events.current, events.validated, epoch
            )
        if checkpoint:
            checkpoint.save_training(events, fold.make_state, accelerator)

        elapsed = timer.stop()
        if progress:
            progress.end_epoch(elapsed, checkpoint and checkpoint.improvements > previous)
        if options.log_epoch_time:
            logging.getLogger(__name__).info("Epoch %d took %.3f s", epoch, elapsed)
        if events.stopped:
            break


def _train_epoch(config, fold, accelerator, validate_this_epoch):
    options, events = config.trainer, fold.events
    accumulation = options.accumulate_grad_batches
    interval = dataloader.batch_count(fold.train_batches, options.val_check_interval)
    interval = ceil(interval / accumulation) * accumulation

    def on_update():
        events.step += 1
        if config.training.ema:
            fold.average.step()
        if fold.scheduler and not fold.scheduler.t_in_epochs:
            fold.scheduler.step_update(events.step)

    def validate_mid_epoch(step):
        if step >= fold.train_batches or step % interval:
            return False
        scores = validate(config, fold, accelerator)
        stop = events.on_validation(scores, mid_epoch=True)
        if fold.checkpoint:
            fold.checkpoint.save_training(events, fold.make_state, accelerator, mid_epoch=True)
        fold.training_model.train()
        return stop

    mid_epoch = validate_this_epoch and interval < fold.train_batches
    return engine.train_one_epoch(
        fold.training_model,
        dataloader.batches(fold.train_loader, fold.train_batches, events.progress, "train"),
        optimizer=fold.optimizer,
        accelerator=accelerator,
        max_grad_norm=options.gradient_clip_val,
        check_finite=options.check_finite,
        on_update=on_update,
        on_batch_end=validate_mid_epoch if mid_epoch else None,
        **fold.batch_options,
    )


def validate(config, fold, accelerator):
    """Run the scheduled validation on the main rank and share its scores."""
    if not accelerator.is_main_process:
        return runtime.share()
    model = evaluation_model(fold.model, fold.average)
    items = dataloader.batches(fold.valid_loader, fold.val_batches, fold.events.progress, "val")
    scores = fold.validate_epoch(model, items, **fold.batch_options)
    return runtime.share(scores) if accelerator.use_distributed else scores


@hydra.main(
    config_path=str(CONFIG_DIR), config_name="train", execution_whitelist=EXECUTION_WHITELIST
)
def main(config: DictConfig):
    train(config)


main = runtime.training_cli(main, worker=train_fold)

if __name__ == "__main__":
    main()
