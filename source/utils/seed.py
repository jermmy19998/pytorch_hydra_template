"""Random streams for training and data loading."""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    # NumPy's legacy RNG accepts only unsigned 32-bit seeds.
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)  # CPU and all CUDA devices.


def seed_worker(worker_id: int) -> None:
    """Use the worker seed assigned by PyTorch, including its high bits."""
    seed = torch.initial_seed()
    random.seed(seed)
    np.random.seed(np.random.SeedSequence(seed).generate_state(4))


def set_loader_epoch(loader, epoch: int) -> None:
    """Reconstruct the same shuffle and worker streams after an epoch-boundary resume."""
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    if hasattr(loader, "epoch_seed"):
        loader.generator.manual_seed((loader.epoch_seed + epoch) % 2**64)
