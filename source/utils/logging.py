import logging
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf


def current_rank():
    return dist.get_rank() if dist.is_initialized() else 0


def rank_zero_only(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not current_rank():
            return fn(*args, **kwargs)

    return wrapped


class RankedLogger(logging.LoggerAdapter):
    def __init__(self, name=__name__, rank_zero_only=False, extra=None):
        super().__init__(logging.getLogger(name), extra or {})
        self.rank_zero_only = rank_zero_only

    def log(self, level, msg, *args, rank=None, **kwargs):
        actual = current_rank()
        if (self.rank_zero_only and actual) or rank not in (None, actual):
            return
        super().log(level, f"[rank {actual}] {msg}", *args, **kwargs)


log = RankedLogger(__name__, rank_zero_only=True, extra={"epoch_detail": True})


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


@rank_zero_only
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
        logger.log_hyperparams(hparams)


def record_metrics(stage, scores, *, epoch, step, loggers):
    values = {f"{stage}/{key}": value for key, value in scores.items()}
    log.info("epoch=%d step=%d %s", epoch, step, values)
    for logger in loggers:
        logger.log_metrics({"epoch": epoch, **values}, step)
    return {key: torch.tensor(value) for key, value in values.items()}


def task_wrapper(task_func):
    """Report failures without swallowing the original traceback."""

    task_log = RankedLogger(task_func.__module__, rank_zero_only=True)

    @wraps(task_func)
    def wrap(cfg):
        try:
            return task_func(cfg=cfg)
        except Exception:
            task_log.exception("Task failed")
            raise
        finally:
            task_log.info("Output dir: %s", cfg.paths.output_dir)

    return wrap
