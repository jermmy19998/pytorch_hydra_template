"""Seed, configure and construct the PyTorch runtime."""

import random
from contextlib import contextmanager

import numpy as np
import torch
from hydra.utils import call as initialize
from more_itertools import first_true
from omegaconf import DictConfig

from .logging import current_rank


def seed_everything(seed: int) -> None:
    from timm.utils import random_seed

    # Only NumPy needs truncation for seeds outside its unsigned 32-bit range.
    if 0 <= seed < 2**32:
        return random_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def amp_dtype_for(device, precision):
    dtype = {
        "32": None,
        "32-true": None,
        "16": torch.float16,
        "16-mixed": torch.float16,
        "bf16": torch.bfloat16,
        "bf16-mixed": torch.bfloat16,
    }[str(precision)]
    return torch.bfloat16 if device.type == "cpu" and dtype == torch.float16 else dtype


@contextmanager
def training_flags(deterministic, detect_anomaly, benchmark=False):
    cudnn = torch.backends.cudnn
    old_flags = cudnn.deterministic, cudnn.benchmark
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        cudnn.deterministic = deterministic
        cudnn.benchmark = benchmark and not deterministic
        torch.use_deterministic_algorithms(deterministic)
        with torch.autograd.set_detect_anomaly(detect_anomaly):
            yield
    finally:
        cudnn.deterministic, cudnn.benchmark = old_flags
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _instances(config, stack=None):
    if config and not isinstance(config, DictConfig):
        raise TypeError("Expected a Hydra config group")
    instances = []
    for item in (config or {}).values():
        if isinstance(item, DictConfig) and "_target_" in item:
            obj = initialize(item, _convert_="all")
            if stack is not None:
                stack.callback(obj.close)
            instances.append(obj)
    return instances


def build_components(cfg, stack):
    if cfg.get("seed") is not None:
        seed_everything(cfg.seed + current_rank())
    model = initialize(cfg.model)
    callbacks = _instances(cfg.get("callbacks"))
    loggers = []
    if not current_rank() and not cfg.trainer.get("fast_dev_run"):
        loggers = _instances(cfg.get("logger"), stack)
    return model, callbacks, loggers


def find_callback(callbacks, cls):
    return first_true(callbacks, pred=lambda cb: isinstance(cb, cls))
