"""Reusable loader construction, worker seeds and distributed sampling."""

import torch
from torch.utils.data import DataLoader, DistributedSampler

from source.dataset.components.spatial import detection_collate
from source.utils.seed import seed_worker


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
        train
        and data.task not in ("segmentation", "detection")
        and local_count > 1
        and local_count % batch_size == 1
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
        collate_fn=detection_collate if data.task == "detection" else None,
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
            collate_fn=detection_collate if data.task == "detection" else None,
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
        collate_fn=detection_collate if data.task == "detection" else None,
    )
