import json
import logging
import os
import re
from pathlib import Path

import torch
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


def run_metadata(cfg):
    """Use the same searchable identity in logs and the saved checkpoint."""
    folder = Path(cfg.paths.output_dir).resolve()
    fold = cfg.get("fold")
    root = folder.parent if folder.name == f"fold_{fold}" else folder
    run_id = cfg.get("run_id", root.name)
    if root.name.endswith(f"_{run_id}"):
        run_id = root.name
    name = f"{run_id}_fold{fold}" if fold is not None else run_id
    swanlab = (cfg.get("logger") or {}).get("swanlab")
    return {
        "run_name": name,
        "swanlab_name": (swanlab.get("name") or name) if swanlab else None,
        "output_dir": str(folder),
        "seed": cfg.get("seed"),
        "lr": cfg.optimizer.get("lr"),
        "batch_size": cfg.data.get("batch_size"),
        "fold": fold,
    }


def open_loggers(cfg, model, run, stack):
    """Close each logger at fold exit, including when a later logger fails to start."""
    from hydra.utils import instantiate

    loggers = []
    for config in cfg.logger.values():
        if config is not None:
            logger = instantiate(config, _convert_="all")
            stack.callback(logger.close)
            loggers.append(logger)
    log_hyperparameters(cfg, model, loggers, run)
    return loggers


def log_hyperparameters(cfg, model, loggers, run=None):
    hparams = dict(run or run_metadata(cfg))
    cfg = OmegaConf.to_container(cfg)
    fields = ("model", "optimizer", "scheduler", "loss", "metric", "data", "trainer", "top_k")
    fields += ("callbacks", "extras", "task_name", "tags", "ckpt_path")
    hparams.update({key: cfg.get(key) for key in fields})
    hparams["aggregation"] = cfg.get("aggregation", "none")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hparams["model/params/total"] = total
    hparams["model/params/trainable"] = trainable
    hparams["model/params/non_trainable"] = total - trainable
    for logger in loggers:
        logger.log_hyperparams(redact(hparams))


def record_metrics(stage, scores, *, epoch, step, loggers):
    values = {f"{stage}/{key}": value for key, value in scores.items()}
    log.info("epoch=%d step=%d %s", epoch, step, values)
    for logger in loggers:
        logger.log_metrics({"epoch": epoch, **values}, step)
    return {key: torch.tensor(value) for key, value in values.items()}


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
