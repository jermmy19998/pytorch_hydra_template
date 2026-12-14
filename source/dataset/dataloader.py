"""Reusable loader construction, worker seeds and distributed sampling."""

import random
from itertools import islice

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler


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


def _loader(dataset, data, batch_size, rank, world_size, *, train=False):
    seed = data.seed
    sampler = None
    if world_size > 1:
        # Training requires equal step counts. Evaluation must not count padded examples.
        sampler = (
            DistributedSampler(dataset, world_size, rank, seed=seed or 0)
            if train
            else range(rank, len(dataset), world_size)
        )
    # BatchNorm1d cannot train on a singleton tail. Never drop validation samples.
    local_count = len(sampler) if sampler is not None else len(dataset)
    drop_tail = (
        train and dataset.drop_singleton and local_count > 1 and local_count % batch_size == 1
    )
    # Keep sampler order shared across ranks but worker streams independent.
    stream = 0 if train else 1
    base = ((seed or 0) + (rank * 3 + stream) * 1_000_003) % 2**64
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        drop_last=drop_tail,
        sampler=sampler,
        generator=torch.Generator().manual_seed(base) if seed is not None else None,
        worker_init_fn=seed_worker if seed is not None else None,
        num_workers=data.num_workers,
        pin_memory=data.pin_memory,
        collate_fn=dataset.collate_fn,
    )

    if seed is not None:
        loader.epoch_seed = base
    return loader


def build_loaders(data, split, *, rank=0, world_size=1, overfit=False):
    """Shard training evenly, validation without padding, and keep OOF unsharded."""
    batch_size, remainder = divmod(data.batch_size, world_size)
    if remainder or batch_size < 1:
        raise ValueError("Global batch_size must be a positive multiple of world_size")
    if overfit:
        fixed = DataLoader(
            split.train,
            batch_size=batch_size,
            collate_fn=split.train.collate_fn,
            sampler=range(rank, len(split.train), world_size),
        )
        return fixed, fixed
    return (
        _loader(split.train, data, batch_size, rank, world_size, train=True),
        _loader(split.valid, data, batch_size, rank, world_size),
    )


def oof_loader(data, split, batch_size):
    return DataLoader(
        split.valid,
        batch_size=batch_size,
        num_workers=data.num_workers,
        pin_memory=data.pin_memory,
        collate_fn=split.valid.collate_fn,
    )


def batch_count(loader, limit):
    if isinstance(limit, int) and limit > 0:
        return min(len(loader), limit)
    if isinstance(limit, float) and 0 < limit <= 1:
        return max(1, int(len(loader) * limit))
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
