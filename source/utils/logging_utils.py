from pathlib import Path

import torch
from omegaconf import OmegaConf

from source.utils import pylogger
from source.utils.pylogger import rank_zero_only

log = pylogger.RankedLogger(__name__, rank_zero_only=True, extra={"epoch_detail": True})


def run_metadata(cfg):
    """Use the same searchable identity in logs and the saved checkpoint."""
    folder = Path(cfg.paths.output_dir).resolve()
    fold = cfg.data.get("fold")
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


@rank_zero_only
def log_hyperparameters(cfg, model, loggers, run=None):
    hparams = dict(run or run_metadata(cfg))
    cfg = OmegaConf.to_container(cfg)
    for key in ("model", "optimizer", "scheduler", "loss", "metric"):
        hparams[key] = cfg.get(key)

    # save number of model parameters
    hparams["model/params/total"] = sum(p.numel() for p in model.parameters())
    hparams["model/params/trainable"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    hparams["model/params/non_trainable"] = sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )

    hparams["data"] = cfg["data"]
    hparams["aggregation"] = cfg.get("aggregation", "none")
    hparams["top_k"] = cfg.get("top_k")
    hparams["trainer"] = cfg["trainer"]

    hparams["callbacks"] = cfg.get("callbacks")
    hparams["extras"] = cfg.get("extras")

    hparams["task_name"] = cfg.get("task_name")
    hparams["tags"] = cfg.get("tags")
    hparams["ckpt_path"] = cfg.get("ckpt_path")

    # send hparams to all loggers
    for logger in loggers:
        logger.log_hyperparams(hparams)


def record_metrics(stage, scores, *, epoch, step, loggers):
    values = {f"{stage}/{key}": value for key, value in scores.items()}
    log.info("epoch=%d step=%d %s", epoch, step, values)
    for logger in loggers:
        logger.log_metrics({"epoch": epoch, **values}, step)
    return {key: torch.tensor(value) for key, value in values.items()}
