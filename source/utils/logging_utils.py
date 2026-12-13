import torch
from omegaconf import OmegaConf

from source.utils import pylogger
from source.utils.pylogger import rank_zero_only

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


@rank_zero_only
def log_hyperparameters(cfg, model, loggers):
    cfg = OmegaConf.to_container(cfg)
    hparams = {}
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
    hparams["trainer"] = cfg["trainer"]

    hparams["callbacks"] = cfg.get("callbacks")
    hparams["extras"] = cfg.get("extras")

    hparams["task_name"] = cfg.get("task_name")
    hparams["tags"] = cfg.get("tags")
    hparams["ckpt_path"] = cfg.get("ckpt_path")
    hparams["seed"] = cfg.get("seed")

    # send hparams to all loggers
    for logger in loggers:
        logger.log_hyperparams(hparams)


def record_metrics(stage, scores, *, epoch, step, loggers):
    values = {f"{stage}/{key}": value for key, value in scores.items()}
    log.info("epoch=%d step=%d %s", epoch, step, values)
    for logger in loggers:
        logger.log_metrics({"epoch": epoch, **values}, step)
    return {key: torch.tensor(value) for key, value in values.items()}
