"""Hydra entry point and native PyTorch training loop."""

import logging
from math import ceil
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import hydra
import rootutils
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, open_dict

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from configs import CONFIG_DIR
from source import engine
from source.dataset import dataloader
from source.dataset.dataset import build_datasets
from source.dataset.io import fingerprint, freeze_manifest, resolve_folds, training_rows
from source.engine.callbacks import TrainingEvents
from source.engine.checkpoint import evaluation_model, load_weights, prepare_checkpoint
from source.engine.engine import validate_accumulation
from source.engine.optimizer import build_average, build_optimizer, update_swa
from source.engine.scheduler import build_scheduler, step_scheduler
from source.utils import runtime
from source.utils.console import extras
from source.utils.logging import open_loggers, run_metadata, summarize_run


def train(cfg: DictConfig):
    """Select the folds once and report only results from this invocation."""
    rows = training_rows(cfg.data)
    folds = resolve_folds(cfg, rows)
    if cfg.ckpt_path and len(folds) != 1:
        raise ValueError("Resume requires exactly one fold")

    runtime.check_output(cfg)
    root = Path(cfg.paths.output_dir)
    manifest_hash = freeze_manifest(cfg, rows, folds, root)
    data_hash = fingerprint(rows, manifest_hash) if cfg.hash_files else manifest_hash
    extras(cfg)

    jobs = []
    for fold in folds:
        job = cfg.copy()
        job.fold = fold
        with open_dict(job):
            job.fold_sha256 = manifest_hash
            job.data_sha256 = data_hash
        job.paths.output_dir = str(root / f"fold_{fold}")
        jobs.append(job)

    results = runtime.run_folds(jobs, rows, train_fold)
    scores = summarize_run(results, root)
    if cfg.oof and not cfg.trainer.fast_dev_run:
        from source.engine.oof import summarize_oof

        scores.update(
            summarize_oof(results, rows, root, cfg.metric.monitor, cfg.aggregation, cfg.top_k)
        )
    objects = results[folds[0]] if len(folds) == 1 else {"folds": results}
    return scores, objects


def setup_fold(cfg, rows, device, stack, *, accelerator=None, concurrent=False):
    """Create fresh training components and output streams for this fold."""
    options = cfg.trainer
    primary = accelerator is None or accelerator.is_main_process
    accumulation = options.accumulate_grad_batches
    validate_accumulation(accumulation)
    if accelerator and cfg.data.batch_size % accelerator.num_processes:
        raise ValueError("Global batch size must be divisible by the number of processes")
    if cfg.seed is not None:
        runtime.seed_everything(cfg.seed)

    split = build_datasets(cfg.data, cfg.fold, rows, manifest_hash=cfg.fold_sha256)
    train_loader, valid_loader = dataloader.build_loaders(
        cfg.data, split, seed=cfg.seed, overfit=options.overfit_batches
    )
    model = runtime.build_model(cfg.model, restore=bool(cfg.ckpt_path)).to(device)
    net = torch.compile(model) if options.compile else model
    if accelerator:
        net, train_loader = accelerator.prepare(net, train_loader)

    count = dataloader.batch_count(len(train_loader), dataloader.batch_limit(options, "train"))
    optimizer = build_optimizer(cfg.optimizer, model)
    scheduler = build_scheduler(cfg.get("scheduler"), optimizer, ceil(count / accumulation))
    dtype = runtime.amp_dtype_for(device, options.precision)
    criterion = instantiate(cfg.loss)
    batch = {
        "device": device,
        "criterion": criterion.to(device) if hasattr(criterion, "to") else criterion,
        "metrics": {
            name: instantiate(node, _partial_=True) for name, node in cfg.metric.metrics.items()
        },
        "amp_dtype": dtype,
    }

    callbacks = instantiate(cfg.get("callbacks"), _convert_="all") or {}
    checkpoint = None if options.fast_dev_run else callbacks.get("model_checkpoint")
    progress = callbacks.get("rich_progress_bar") if primary else None
    run, loggers = run_metadata(cfg), []
    run["data_sha256"] = cfg.data_sha256
    if primary:
        if cfg.snapshot and not options.fast_dev_run:
            from source.utils.snapshot import save_snapshot

            run.update(save_snapshot(cfg, split, device, data_sha256=cfg.data_sha256))
        if cfg.get("logger") and not options.fast_dev_run:
            loggers = open_loggers(cfg, model, run, stack)
        if summary := callbacks.get("model_summary"):
            summary.show(model)
        if progress:
            stack.enter_context(progress.display(cfg.fold, parallel=concurrent))

    components = {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "average": build_average(model, cfg),
        "scaler": torch.amp.GradScaler(device.type, enabled=dtype == torch.float16),
        "early": callbacks.get("early_stopping"),
        "device": device,
        "data": split.metadata,
    }
    start, step, best, make_state = prepare_checkpoint(
        cfg,
        checkpoint,
        run,
        components,
        world_size=accelerator.num_processes if accelerator else 1,
    )
    if progress:
        progress.objective = cfg.objective
        progress.monitor = cfg.metric.monitor.removeprefix("val/")
    events = TrainingEvents(
        monitor=cfg.metric.monitor,
        mode=cfg.metric.mode,
        early=components["early"],
        progress=progress,
        loggers=loggers,
        check_finite=options.check_finite,
        min_epochs=options.min_epochs,
        step=step,
        best=best,
    )
    return SimpleNamespace(
        **components,
        start=start,
        checkpoint=checkpoint,
        make_state=make_state,
        net=net,
        split=split,
        train_loader=train_loader,
        valid_loader=valid_loader,
        count=count,
        batch=batch,
        events=events,
    )


def train_fold(
    cfg, rows, device, stack, *, accelerator=None, concurrent=False, return_objects=True
):
    fold = setup_fold(cfg, rows, device, stack, accelerator=accelerator, concurrent=concurrent)
    events = fold.events
    checkpoint, progress = fold.checkpoint, events.progress
    primary = not accelerator or accelerator.is_main_process
    options = cfg.trainer
    start = fold.start
    epochs = 1 if options.fast_dev_run else options.max_epochs
    if epochs <= start or options.check_val_every_n_epoch < 1:
        raise ValueError("Check max_epochs and check_val_every_n_epoch")

    accumulation = options.accumulate_grad_batches
    interval = dataloader.batch_count(fold.count, options.val_check_interval)
    interval = ceil(interval / accumulation) * accumulation

    val_count = dataloader.batch_count(
        len(fold.valid_loader), dataloader.batch_limit(options, "val")
    )

    def on_update():
        events.step += 1
        if cfg.ema:
            fold.average.update_parameters(fold.model)
        if cfg.get("scheduler") and cfg.scheduler.interval == "step":
            step_scheduler(fold.scheduler, cfg.scheduler, events.metrics, False, events.step - 1)

    def validate():
        if not primary:
            return runtime.share()
        model = evaluation_model(fold.model, fold.average)
        items = dataloader.batches(fold.valid_loader, val_count, progress, "val")
        if cfg.aggregation == "none":
            scores = engine.valid_one_epoch(model, items, **fold.batch)
        else:
            from source.engine.aggregation import validate_volumes

            records = (
                fold.split.train_records if options.overfit_batches else fold.split.valid_records
            )
            scores = validate_volumes(
                model, items, records, cfg.aggregation, cfg.top_k, cfg.objective, **fold.batch
            )
        return runtime.share(scores) if accelerator else scores

    def check_batch(step):
        if step < fold.count and step % interval == 0:
            stop = events.on_validation(validate(), mid_epoch=True)
            if checkpoint:
                checkpoint.save_training(events, fold.make_state, accelerator, mid_epoch=True)
            fold.net.train()
            return stop

    for epoch in range(start, epochs):
        started = perf_counter()
        previous = checkpoint.improvements if checkpoint else 0
        events.begin(epoch, epochs, fold.optimizer.param_groups[0]["lr"])
        dataloader.set_loader_epoch(fold.train_loader, epoch)
        due = options.fast_dev_run or (epoch + 1) % options.check_val_every_n_epoch == 0

        train_scores = engine.train_one_epoch(
            fold.net,
            dataloader.batches(fold.train_loader, fold.count, events.progress, "train"),
            optimizer=fold.optimizer,
            accelerator=accelerator,
            scaler=fold.scaler,
            max_grad_norm=options.gradient_clip_val,
            accumulate_grad_batches=accumulation,
            check_finite=options.check_finite,
            on_update=on_update,
            on_batch_end=check_batch if due and interval < fold.count else None,
            **fold.batch,
        )
        events.record("train", train_scores)
        if cfg.swa and epoch + 1 >= cfg.swa_start:
            update_swa(fold.average, fold.model, fold.train_loader, fold.count, device)
        if due and not events.stopped:
            events.on_validation(validate(), mid_epoch=False)
        if cfg.get("scheduler") and cfg.scheduler.interval == "epoch":
            step_scheduler(fold.scheduler, cfg.scheduler, events.metrics, events.validated, epoch)
        if checkpoint:
            checkpoint.save_training(events, fold.make_state, accelerator)
        elapsed = perf_counter() - started
        if progress:
            progress.end_epoch(elapsed, checkpoint and checkpoint.improvements > previous)
        if options.get("profiler"):
            logging.getLogger(__name__).info("Epoch %d took %.3f s", epoch, elapsed)
        if events.stopped:
            break

    path = checkpoint.inference_path() if checkpoint and primary else None
    if progress and path:
        progress.show_checkpoint(path)
    oof_path = None
    if cfg.oof and not options.fast_dev_run and primary:
        from source.engine.oof import generate_oof

        model = evaluation_model(fold.model, fold.average)
        if path:
            load_weights(model, path)
        scores, oof_path = generate_oof(
            model,
            dataloader.build_loader(fold.split.valid, cfg.data),
            fold.split.valid_records,
            fold=cfg.fold,
            output_dir=cfg.paths.output_dir,
            aggregation=cfg.aggregation,
            top_k=cfg.top_k,
            objective=cfg.objective,
            **fold.batch,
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
            cfg=cfg,
            model=fold.model,
            scheduler=fold.scheduler,
            criterion=fold.batch["criterion"],
            split=fold.split,
            global_step=events.step,
        )
    return result


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="train_job")
def main(cfg: DictConfig):
    train(cfg)


main = runtime.training_cli(main, worker=train_fold)

if __name__ == "__main__":
    main()
