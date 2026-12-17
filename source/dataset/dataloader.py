"""Reusable loader construction, worker seeds and sampling."""

from itertools import islice

import torch

from configs import instantiate


def set_loader_epoch(loader, epoch: int, *, seed=None) -> None:
    """Reconstruct the same shuffle and worker streams after an epoch-boundary resume."""
    if hasattr(loader, "set_epoch"):
        loader.set_epoch(epoch)
    elif hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    # Accelerate rebuilds the loader without its original epoch_seed attribute.
    base = getattr(loader, "epoch_seed", seed)
    if base is not None and loader.generator is not None:
        loader.generator.manual_seed((base + epoch) % 2**64)


def build_loader(dataset, data, *, seed=None, train=False):
    options = {}
    if train:
        # Avoid a final singleton batch for models using BatchNorm.
        singleton = len(dataset) > 1 and len(dataset) % data.batch_size == 1
        options["drop_last"] = data.loader.get("drop_last", singleton)
    elif data.loader.get("drop_last"):
        options["drop_last"] = False
    if seed is not None:
        base = (seed if train else seed + 1_000_003) % 2**64
        options["generator"] = torch.Generator().manual_seed(base)

    loader = instantiate(data.loader, _partial_=True)(
        dataset,
        batch_size=data.batch_size,
        shuffle=train,
        num_workers=data.num_workers,
        pin_memory=data.get("pin_memory", False),
        **options,
    )
    if seed is not None:
        loader.epoch_seed = base
    return loader


def build_loaders(data, split, *, seed=None, overfit=False):
    batch_size = data.batch_size
    if overfit:
        fixed = instantiate(data.loader, _partial_=True)(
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


def batches(loader, count, progress, stage):
    items = islice(loader, count)
    return progress.wrap(items, count, stage) if progress else items
