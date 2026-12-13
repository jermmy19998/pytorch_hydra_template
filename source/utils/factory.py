"""Small setup helpers shared by the two Hydra entry points."""

import os

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel

from source.engine.distributed import device_for

from .logging import current_rank
from .seed import seed_everything


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def local_rank():
    return int(os.environ.get("LOCAL_RANK", "0")) if dist.is_initialized() else 0


def build_device(options):
    if options.get("strategy") == "ddp" and "LOCAL_RANK" not in os.environ:
        raise ValueError(
            "DDP requires torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp"
        )
    if options.get("strategy", "auto") not in ("auto", "ddp"):
        raise ValueError(f"Unsupported strategy: {options.strategy}")
    if options.get("profiler") not in (None, "simple"):
        raise ValueError("Supported profiler: simple")
    if options.devices not in ("auto", int(os.environ.get("LOCAL_WORLD_SIZE", world_size()))):
        raise ValueError("trainer.devices must match torchrun --nproc-per-node or be auto")
    return device_for(options.accelerator, local_rank())


def _instances(config):
    if not config:
        return
    if not isinstance(config, DictConfig):
        raise TypeError("Expected a Hydra config group")
    for item in config.values():
        if isinstance(item, DictConfig) and "_target_" in item:
            yield hydra.utils.instantiate(item, _convert_="all")


def instantiate_callbacks(callbacks_cfg):
    return list(_instances(callbacks_cfg))


def instantiate_loggers(logger_cfg, stack=None):
    loggers = []
    for logger in _instances(logger_cfg):
        if stack is not None:
            stack.callback(logger.close)
        loggers.append(logger)
    return loggers


def build_components(cfg, stack):
    if cfg.get("seed") is not None:
        seed_everything(cfg.seed + current_rank())
    model = hydra.utils.instantiate(cfg.model)
    callbacks = instantiate_callbacks(cfg.get("callbacks"))
    loggers = []
    if not current_rank() and not cfg.trainer.get("fast_dev_run"):
        loggers = instantiate_loggers(cfg.get("logger"), stack)
    return model, callbacks, loggers


def find_callback(callbacks, cls):
    return next((cb for cb in callbacks if isinstance(cb, cls)), None)


def wrap_ddp(model, device, sync_batchnorm=False):
    if world_size() == 1:
        return model
    if sync_batchnorm and device.type == "cuda":
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    return DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None
    )
