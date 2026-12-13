"""Small setup helpers shared by the two Hydra entry points."""

import os
from contextlib import contextmanager

import hydra
import torch
import torch.distributed as dist
from omegaconf import open_dict
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from source.engine.distributed import device_for

from .instantiators import instantiate_callbacks, instantiate_loggers
from .logging_utils import log_hyperparameters
from .pylogger import current_rank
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


def build_data(config):
    # Fold selection is an experiment setting, not a dataset constructor argument.
    selected = config.copy()
    with open_dict(selected):
        selected.pop("folds", None)
    return hydra.utils.instantiate(selected)


def build_components(cfg, stack):
    if cfg.get("seed") is not None:
        seed_everything(cfg.seed + current_rank())
    data = build_data(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    callbacks = instantiate_callbacks(cfg.get("callbacks"))
    loggers = []
    if not current_rank() and not cfg.trainer.get("fast_dev_run"):
        loggers = instantiate_loggers(cfg.get("logger"), stack)
        if loggers:
            log_hyperparameters(cfg, model, loggers)
    return model, data, callbacks, loggers


def find_callback(callbacks, cls):
    return next((cb for cb in callbacks if isinstance(cb, cls)), None)


@contextmanager
def setup_stage(data, model, device, stage):
    if local_rank() == 0:
        data.prepare_data()
    if world_size() > 1:
        dist.barrier()
    data.setup(stage, rank=current_rank(), world_size=world_size())
    try:
        model.to(device)
        model.setup(stage)
        yield
    finally:
        data.teardown(stage)


def wrap_ddp(model, device, sync_batchnorm=False):
    if world_size() == 1:
        return model
    if sync_batchnorm and device.type == "cuda":
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    return DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None
    )


def training_loaders(data, overfit):
    if not overfit:
        return data.train_dataloader(), data.val_dataloader()
    fixed = DataLoader(
        data.data_train,
        batch_size=data.batch_size_per_device,
        sampler=range(current_rank(), len(data.data_train), world_size()),
    )
    return fixed, fixed
