"""Select existing CSV fold IDs without altering their membership."""

import re

from omegaconf import ListConfig

from .manifest import fold_id, sort_key, training_rows


def fold_overrides(args):
    """Expand fold shorthand before Hydra interprets commas as a sweep."""
    selectors = [a for a in args if a.startswith(("fold=", "data.folds="))]
    if not selectors:
        return args
    if len(selectors) != 1 or selectors[0].startswith("data."):
        raise ValueError("Use fold=... once, not data.folds")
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
    return [f"fold={value}" if item == arg else item for item in args]


def selected_folds(cfg, rows=None):
    if rows is None:
        rows = training_rows(cfg.data)
    available = sorted({r["fold"] for r in rows.values()}, key=sort_key)
    folds = cfg.fold
    if folds == "all":
        folds = available
    elif type(folds) in (int, str):
        folds = [folds]
    if (
        not isinstance(folds, (list, ListConfig))
        or not folds
        or any(type(f) not in (int, str) or f not in available for f in folds)
    ):
        raise ValueError(f"Choose fold IDs from {available}")
    if len(set(folds)) != len(folds):
        raise ValueError("Duplicate fold IDs")
    if len(folds) > 1 and cfg.get("ckpt_path"):
        raise ValueError("Resume only one fold at a time with ckpt_path")
    return list(folds)
