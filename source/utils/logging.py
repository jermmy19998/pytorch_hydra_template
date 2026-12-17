import csv
import json
import logging
import os
import re
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import LoggerType
from omegaconf import OmegaConf

log = logging.LoggerAdapter(logging.getLogger(__name__), {"epoch_detail": True})


def redact(value):
    """Remove credential fields before publishing structured configuration."""
    if isinstance(value, dict):
        return {
            key: (
                "[redacted]"
                if re.search(
                    r"password|passwd|secret|token|api[_-]?key|private[_-]?key|authorization|access[_-]?key",
                    str(key),
                    re.IGNORECASE,
                )
                else redact(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def run_metadata(config):
    """Use the same searchable identity in logs and the saved checkpoint."""
    folder = Path(config.paths.output_dir).resolve()
    fold = config.training.fold
    root = folder.parent if folder.name == f"fold_{fold}" else folder
    run_id = config.get("run_id", root.name)
    if root.name.endswith(f"_{run_id}"):
        run_id = root.name
    name = f"{run_id}_fold{fold}" if fold is not None else run_id
    swanlab = (config.get("logger") or {}).get("swanlab")
    return {
        "run_name": name,
        "swanlab_name": (swanlab.get("name") or name) if swanlab else None,
        "output_dir": str(folder),
        "seed": config.training.seed,
        "lr": config.optimizer.get("lr"),
        "batch_size": config.data.get("batch_size"),
        "fold": fold,
    }


class CSVLogger:
    name = "csv"

    def __init__(self, save_dir, name="csv", prefix=""):
        self.folder = Path(save_dir) / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.file = (self.folder / "metrics.csv").open("w+", encoding="utf-8", newline="")
        self.fields = ["step", "epoch"]
        self.writer = csv.DictWriter(self.file, fieldnames=self.fields)
        self.writer.writeheader()

    def store_init_configuration(self, params):
        (self.folder / "hparams.yaml").write_text(
            OmegaConf.to_yaml(params, sort_keys=True), encoding="utf-8"
        )

    def log(self, metrics, step):
        row = {
            "step": step,
            **{self.prefix + k if k != "epoch" else k: v for k, v in metrics.items()},
        }
        new_fields = [key for key in row if key not in self.fields]
        if new_fields:
            # Extend the header only when a new stage or metric first appears.
            self.file.seek(0)
            previous = list(csv.DictReader(self.file))
            self.file.seek(0)
            self.file.truncate()
            self.fields.extend(new_fields)
            self.writer.writeheader()
            self.writer.writerows(previous)
        self.writer.writerow(row)
        self.file.flush()

    def finish(self):
        self.file.close()


def open_loggers(config, model, run, stack, accelerator):
    """Use one tracker session per fold without closing the DDP process group."""
    from accelerate.tracking import get_available_trackers

    from configs import instantiate

    params = hyperparameters(config, model, run)
    loggers = []
    trackers = {}
    projects = {}
    for name, node in config.logger.items():
        if node is None:
            continue
        if name == "csv":
            csv_logger = instantiate(node, _convert_="all")
            stack.callback(csv_logger.finish)
            csv_logger.store_init_configuration(params)
            loggers.append(csv_logger)
            continue
        kind = LoggerType(name)
        if kind not in get_available_trackers():
            raise ImportError(f'logger={name} requires python -m pip install -e ".[{name}]"')
        options = OmegaConf.to_container(node, resolve=True)
        projects[name] = options.pop("project", config.project_name)
        if kind == LoggerType.SWANLAB:
            options["name"] = run["swanlab_name"]
        elif kind == LoggerType.WANDB:
            options["dir"] = options.pop("save_dir")
            options["mode"] = "offline" if options.pop("offline", False) else "online"
            if options.get("id"):
                options.setdefault("resume", "allow")
        trackers[name] = options

    if trackers:
        project = next(iter(projects.values()))
        accelerator.log_with = list(trackers)
        if len(set(projects.values())) > 1:
            from accelerate.tracking import SwanLabTracker, WandBTracker

            accelerator.log_with = [
                SwanLabTracker(projects["swanlab"], **trackers["swanlab"]),
                WandBTracker(projects["wandb"], **trackers["wandb"]),
            ]
        try:
            accelerator.init_trackers(project, config=params, init_kwargs=trackers)
        finally:
            for tracker in accelerator.trackers:
                stack.callback(tracker.finish)
        loggers.append(accelerator)
    return loggers


def hyperparameters(config, model, run):
    from configs import resolved_fields

    hparams = dict(run)
    hparams["epochs"] = config.training.epochs
    fields = ("model", "optimizer", "scheduler", "loss", "metric", "data", "trainer", "top_k")
    fields += ("callbacks", "task_name", "tags", "ckpt_path")

    hparams.update(resolved_fields(config, fields))
    hparams["aggregation"] = config.get("aggregation", "none")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hparams["model/params/total"] = total
    hparams["model/params/trainable"] = trainable
    hparams["model/params/non_trainable"] = total - trainable
    return redact(hparams)


def record_metrics(stage, scores, *, epoch, step, loggers):
    values = {f"{stage}/{key}": value for key, value in scores.items()}
    log.info("epoch=%d step=%d %s", epoch, step, values)
    for logger in loggers:
        if not isinstance(logger, Accelerator):
            logger.log({"epoch": epoch, **values}, step=step)
            continue
        # The two SDKs use different step conventions for repeated validation events.
        for tracker in logger.trackers:
            emit = logger.log if len(logger.trackers) == 1 else tracker.log
            metrics = {"epoch": epoch, **values}
            if tracker.name == LoggerType.WANDB.value:
                emit({"trainer/global_step": step, **metrics})
                continue
            if tracker.name == LoggerType.SWANLAB.value:
                if getattr(tracker, "last_epoch_step", None) == step:
                    metrics.pop("epoch")
                tracker.last_epoch_step = step
            emit(metrics, step=step)
    return {key: torch.tensor(value, dtype=torch.float32) for key, value in values.items()}


def summarize_run(results, output_dir):
    """Summarize selected folds and index the weights actually used for inference."""
    root = Path(output_dir)
    metrics = {fold: result["metrics"] for fold, result in results.items()}
    checkpoints = {fold: result["inference_path"] for fold, result in results.items()}
    common = set.intersection(*(set(scores) for scores in metrics.values()))
    aggregated = {
        key: torch.stack([scores[key] for scores in metrics.values()]).mean() for key in common
    }
    paths = {
        str(fold): os.path.relpath(path, root) if path else None
        for fold, path in checkpoints.items()
    }
    if any(paths.values()):
        (root / "checkpoints.json").write_text(
            json.dumps(paths, indent=2) + "\n", encoding="utf-8"
        )
    return aggregated


def open_outputs(config, fold, run, stack, concurrent, accelerator):
    """Only the main process writes snapshots and owns the display and loggers."""
    from grayai.callbacks import ProgressBar, RichModelSummary

    loggers = []
    if not config.trainer.fast_dev_run:
        if config.snapshot:
            from source.utils.snapshot import save_snapshot

            run.update(
                save_snapshot(config, fold.split, fold.device, data_sha256=config.data_sha256)
            )
        if config.get("logger"):
            loggers = open_loggers(config, fold.model, run, stack, accelerator)

    RichModelSummary().show(fold.model)
    progress = ProgressBar(monitor=config.metric.monitor)
    stack.enter_context(progress.display(config.training.fold, parallel=concurrent))
    return progress, loggers


def write_report(path, data):
    from source.engine.checkpoint import atomic_output

    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
