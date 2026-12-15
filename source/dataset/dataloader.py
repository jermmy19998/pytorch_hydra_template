"""Reusable loader construction, worker seeds and sampling."""

import random
from itertools import islice

import numpy as np
import torch
from hydra.utils import call as initialize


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


def build_loader(dataset, data, *, seed=None, train=False):
    batch_size = data.batch_size
    local_count = len(dataset)
    drop_tail = train and local_count > 1 and local_count % batch_size == 1
    stream = 0 if train else 1
    base = ((seed or 0) + stream * 1_000_003) % 2**64
    loader = initialize(data.loader, _partial_=True)(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        drop_last=drop_tail,
        generator=torch.Generator().manual_seed(base) if seed is not None else None,
        worker_init_fn=seed_worker if seed is not None else None,
        num_workers=data.num_workers,
        pin_memory=data.pin_memory,
    )

    if seed is not None:
        loader.epoch_seed = base
    return loader


def build_loaders(data, split, *, seed=None, overfit=False):
    batch_size = data.batch_size
    if overfit:
        fixed = initialize(data.loader, _partial_=True)(
            split.train,
            batch_size=batch_size,
        )
        return fixed, fixed
    return (
        build_loader(split.train, data, seed=seed, train=True),
        build_loader(split.valid, data, seed=seed),
    )


def batch_count(total, limit):
    if type(limit) is int and limit > 0:
        return min(total, limit)
    if isinstance(limit, float) and 0 < limit <= 1:
        return max(1, int(total * limit))
    raise ValueError("Expected a positive batch count or fraction in (0,1]")


def batch_limit(options, stage):
    return (
        int(options.get("fast_dev_run", False))
        or options.get("overfit_batches")
        or options.get(f"limit_{stage}_batches", 1.0)
    )


def batches(loader, count, progress, label):
    items = islice(loader, count)
    return progress.wrap(items, count, label) if progress else items
