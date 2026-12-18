import csv
import json
import os
import re
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from grayai.callbacks import CSVLogger, ProgressBar, SwanLabLogger, WandBLogger
from omegaconf import OmegaConf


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
        "monitor": config.metric.monitor,
        "metric_targets": {
            key: value._target_
            for key, value in config.metric.items()
            if OmegaConf.is_dict(value) and "_target_" in value
        },
    }


def open_loggers(config, model, run, stack):
    """Create GrayAI loggers only on the main rank, once per fold."""
    from configs import instantiate

    params = hyperparameters(config, model, run)
    loggers = []
    for name, node in config.logger.items():
        if node is None:
            continue
        options = OmegaConf.to_container(node, resolve=True)
        target = {"_target_": options.pop("_target_")}
        if name == "csv":
            folder = Path(options["save_dir"]) / options.get("name", "csv")
            logger = instantiate(target, path=str(folder / "metrics.csv"))
            logger.path.write_text("", encoding="utf-8")
            OmegaConf.save(params, folder / "hparams.yaml")
            logger = partial(log_csv, logger, options.get("prefix", ""))
        elif name == "swanlab":
            options["name"] = run["swanlab_name"]
            logger = instantiate(target, _partial_=True)(config=params, **options)
            stack.callback(logger.close)
        elif name == "wandb":
            import wandb

            options["dir"] = options.pop("save_dir")
            options["mode"] = "offline" if options.pop("offline", False) else "online"
            if options.get("id"):
                options.setdefault("resume", "allow")
            session = wandb.init(config=params, **options)
            stack.callback(session.finish)
            logger = instantiate(target, _partial_=True)(run=session)
        else:
            raise ValueError(f"Unknown logger: {name}")
        loggers.append(logger)
    return loggers


def hyperparameters(config, model, run):
    from configs import resolved_fields

    hparams = dict(run)
    hparams["epochs"] = config.training.epochs
    fields = ("model", "optimizer", "scheduler", "loss", "metric", "data", "trainer")
    fields += ("callbacks", "task_name", "tags", "ckpt_path")

    hparams.update(resolved_fields(config, fields))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hparams["model/params/total"] = total
    hparams["model/params/trainable"] = trainable
    hparams["model/params/non_trainable"] = total - trainable
    return redact(hparams)


@contextmanager
def atomic_output(path):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / path.name
        yield output
        output.replace(path)


def log_csv(logger, prefix, step, values):
    """Keep earlier rows when a new stage introduces columns in GrayAI's fixed schema."""
    path = logger.path
    row = {prefix + k if k != "epoch" else k: v for k, v in values.items()}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or []) - {"step"}
            if fields and not fields.issuperset(row):
                fields.update(row)
                previous = list(reader)
            else:
                previous = None
        if previous is not None:
            with atomic_output(path) as tmp, tmp.open("w", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=["step", *sorted(fields)])
                writer.writeheader()
                writer.writerows(previous)
        for key in fields:
            row.setdefault(key, "")
    logger.log(step, row)


def record_metrics(stage, scores, *, epoch, step, loggers):
    values = {f"{stage}/{key}": value for key, value in scores.items()}
    for logger in loggers:
        if isinstance(logger, WandBLogger):
            # W&B commits each event separately, even when train and val share a step.
            logger.log(None, {"trainer/global_step": step, "epoch": epoch, **values})
        elif isinstance(logger, SwanLabLogger):
            logger.log(step, {"epoch": epoch, **values})
        else:
            logger(step, {"epoch": epoch, **values})
    return {key: torch.tensor(value, dtype=torch.float32) for key, value in values.items()}


def log_oof(job, result, scores):
    """The fold's training loggers are closed by the time the best weights are evaluated."""
    progress = ProgressBar(monitor=job.metric.monitor)
    with progress.display(job.training.fold):
        progress.record("oof", scores)
    csv_config = (job.get("logger") or {}).get("csv")
    loggers = []
    if csv_config:
        path = Path(csv_config.save_dir) / csv_config.get("name", "csv") / "metrics.csv"
        loggers.append(partial(log_csv, CSVLogger(path), csv_config.get("prefix", "")))
    values = record_metrics(
        "oof", scores, epoch=result["epoch"], step=result["global_step"], loggers=loggers
    )
    result["metrics"].update(values)


def report_cv(config, table, scores, total):
    from source.dataset.io import write_table

    root = Path(config.paths.output_dir)
    write_table(
        root / "cv_results.csv", table, list(dict.fromkeys(k for row in table for k in row))
    )
    monitor = "oof/" + config.metric.monitor.removeprefix("val/")
    values = torch.tensor([row[monitor] for row in table])
    samples = sum(row["samples"] for row in table)
    loss = sum(row["oof/loss"] * row["samples"] for row in table) / samples
    mean, std = values.mean(), values.std(correction=0)
    write_report(
        root / "cv_summary.json",
        {
            "folds": [row["fold"] for row in table],
            "complete": samples == total,
            "samples": samples,
            "monitor": config.metric.monitor,
            "mean_score": mean.item(),
            "std_score": std.item(),
            "oof_loss": loss,
            "oof_metrics": scores,
            "oof_accuracy": scores.get("acc"),
        },
    )
    return {
        "cv/mean": mean,
        "cv/std": std,
        "oof/loss": torch.tensor(loss),
        **{f"oof/{key}": torch.tensor(value) for key, value in scores.items()},
    }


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


def save_snapshot(config, run):
    """Give GrayAI only the training files and this fold's resolved configuration."""
    import hashlib
    import shutil

    from grayai.utils import snapshot

    from configs import PROJECT_ROOT, resolved_job

    output = Path(run["output_dir"])
    job = redact(resolved_job(config))
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)

        # GrayAI takes one directory. Stage links to avoid copying the source twice.
        def link_file(src, dst):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)

        for name in ("source", "configs"):
            shutil.copytree(
                PROJECT_ROOT / name,
                stage / name,
                symlinks=True,
                copy_function=link_file,
                ignore=shutil.ignore_patterns("__pycache__", ".*", "replay.yaml"),
            )
        package = PROJECT_ROOT / "pyproject.toml"
        if package.is_file() and not package.is_symlink():
            link_file(package, stage / package.name)
        OmegaConf.save(job, stage / "resolved.yaml")
        OmegaConf.save(replay_job(job, run["fold"]), stage / "configs/replay.yaml")
        folder = snapshot(stage, output / "repro")

    # GrayAI skips CSV files. Keep the frozen split alongside the code.
    shutil.copyfile(output / "fold.csv", folder / "fold.csv")
    files = {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }
    run["snapshot_id"] = hashlib.sha256(json.dumps(files).encode()).hexdigest()
    run["snapshot_path"] = str(folder)
    write_report(folder / "manifest.json", {"files": files, "data_sha256": run["data_sha256"]})


def replay_job(job, fold):
    """Point a replay at the frozen split and a fresh output directory."""
    job["training"]["fold"] = [fold]
    job["paths"].update(output_dir="${hydra:runtime.output_dir}", log_dir="logs")
    job["run_id"] = "replay_${now:%Y%m%d_%H%M%S_%f}"
    job["output_policy"] = "error"
    checkpoint = (job.get("callbacks") or {}).get("model_checkpoint")
    if checkpoint:
        checkpoint["directory"] = "${paths.output_dir}/checkpoints"
    for logger in (job.get("logger") or {}).values():
        if logger and "save_dir" in logger:
            logger["save_dir"] = "${paths.output_dir}"
        if logger and "log_dir" in logger:
            logger["log_dir"] = "${paths.output_dir}/swanlog"
    job["data"].update(fold_csv="fold.csv", image_root=None, columns={})
    job["defaults"] = [{"hydra": "logging"}, "_self_"]
    return job


def open_outputs(config, model, run, stack, concurrent):
    """Only the main process writes snapshots and owns the display and loggers."""
    from grayai.callbacks import RichModelSummary

    loggers = []
    if not config.trainer.fast_dev_run:
        if config.snapshot:
            save_snapshot(config, run)
        if config.get("logger"):
            loggers = open_loggers(config, model, run, stack)

    RichModelSummary().show(model)
    progress = ProgressBar(monitor=config.metric.monitor)
    stack.enter_context(progress.display(config.training.fold, parallel=concurrent))
    return progress, loggers


def write_report(path, data):
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
