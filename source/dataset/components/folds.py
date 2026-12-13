"""Deterministic stratified folds for single-label classification."""

import re

import torch
from omegaconf import ListConfig

from .manifest import fold_id, sort_key, training_rows


def assignments_for(targets, num_folds, seed):
    labels = torch.as_tensor(targets)
    if labels.ndim != 1 or not 2 <= num_folds <= len(labels):
        raise ValueError("Expected 1D targets and 2 <= num_folds <= number of samples")
    generator = torch.Generator().manual_seed(seed)
    assignments = torch.empty(len(labels), dtype=torch.long)
    offset = 0
    for label in labels.unique():
        indices = torch.where(labels == label)[0]
        shuffled = indices[torch.randperm(len(indices), generator=generator)]
        # Carry the remainder forward so extra samples do not all land in fold zero.
        assignments[shuffled] = (torch.arange(len(indices)) + offset) % num_folds
        offset = (offset + len(indices)) % num_folds
    return assignments


def mnist_rows(data):
    from torchvision.datasets import MNIST

    labels = MNIST(data.data_dir, train=True, download=True).targets
    assigned = assignments_for(
        labels if data.task == "classification" else torch.zeros_like(labels),
        data.num_folds,
        data.fold_seed,
    )
    return {
        i: {"sample_id": i, "target": y, "fold": f}
        for i, (y, f) in enumerate(zip(labels.tolist(), assigned.tolist(), strict=True))
    }


def stratified_indices(targets, fold, num_folds, seed):
    if not 0 <= fold < num_folds:
        raise ValueError("Expected 0 <= fold < num_folds")
    assignments = assignments_for(targets, num_folds, seed)
    return torch.where(assignments != fold)[0].tolist(), torch.where(assignments == fold)[
        0
    ].tolist()


def fold_overrides(args):
    """Expand fold shorthand before Hydra interprets commas as a sweep."""
    selectors = [a for a in args if a.startswith(("fold=", "data.folds="))]
    if not any(a.startswith("fold=") for a in selectors):
        return args
    if len(selectors) != 1:
        raise ValueError("Specify fold or data.folds only once")
    arg = selectors[0]
    value = arg.split("=", 1)[1]
    if value != "all":
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(,[A-Za-z0-9_][A-Za-z0-9_.-]*)*", value):
            raise ValueError("Use fold=2, fold=0,3 or fold=all")
        value = (
            "["
            + ",".join(
                str(v) if type(v) is int else f'"{v}"' for v in map(fold_id, value.split(","))
            )
            + "]"
        )
    return [f"data.folds={value}" if item == arg else item for item in args]


def selected_folds(cfg, rows=None):
    if rows is None:
        rows = training_rows(cfg.data)
    available = sorted({r["fold"] for r in rows.values()}, key=sort_key) if rows else None
    folds = cfg.data.get("folds")
    if folds is None:
        if cfg.data.get("fold") is None:
            folds = "all" if available else None
            if folds is None:
                return []
        else:
            folds = [cfg.data.fold]
    elif cfg.data.get("fold") is not None:
        raise ValueError("Choose data.fold or data.folds, not both")
    if folds == "all":
        folds = available or list(range(cfg.data.num_folds))
    if not isinstance(folds, (ListConfig, list)) or not folds:
        raise ValueError("data.folds must be a nonempty list or null")
    k = cfg.data.num_folds
    if available:
        if any(type(f) not in (int, str) or f not in available for f in folds):
            raise ValueError(f"Choose fold IDs from {available}")
    elif type(k) is not int or k < 2 or any(type(f) is not int or not 0 <= f < k for f in folds):
        raise ValueError("Expected integer folds in [0, data.num_folds)")
    if len(set(folds)) != len(folds):
        raise ValueError("Duplicate fold IDs")
    if len(folds) > 1 and cfg.get("ckpt_path"):
        raise ValueError("Resume only one fold at a time with ckpt_path")
    if len(folds) > 1 and not cfg.train:
        raise ValueError("Multi-fold jobs require train=true")
    return list(folds)
