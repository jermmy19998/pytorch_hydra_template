"""Canonical CSV contract shared by training, OOF, inference and review."""

import csv
import hashlib
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from omegaconf import ListConfig

if TYPE_CHECKING:
    from torch.utils.data import Dataset


def identifier(raw):
    text = str(raw).strip() if raw is not None else ""
    if not text:
        raise ValueError("Missing sample or fold identifier")
    return int(text) if re.fullmatch(r"0|[1-9][0-9]*", text) else text


def fold_id(raw):
    value = identifier(raw)
    if isinstance(value, str) and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid fold name: {value}")
    return value


def sort_key(value):
    return (isinstance(value, str), value)


def read_rows(path, columns=None, *, require_fold=True, root=None):
    path = Path(path).expanduser().resolve(strict=True)
    base = Path(root).resolve() if root else path.parent
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rename = {src: dest for dest, src in (columns or {}).items() if src}
        if set(rename) - set(fields) or len(rename) != sum(
            bool(s) for s in (columns or {}).values()
        ):
            raise ValueError(f"Missing or duplicated mapped column in {path}")
        names = [rename.get(key, key) for key in fields]
        if len(names) != len(set(names)) or not names:
            raise ValueError("Missing or ambiguous CSV headers")
        rows = {}
        for line, raw in enumerate(reader, 2):
            if None in raw or None in raw.values():
                raise ValueError(f"Malformed CSV row {line}")
            row = {rename.get(k, k): v.strip() for k, v in raw.items()}
            idx = identifier(row.get("sample_id", row.get("filepath")))
            if idx in rows:
                raise ValueError(f"Duplicate sample_id {idx}")
            row["sample_id"] = idx
            if require_fold or row.get("fold"):
                row["fold"] = fold_id(row.get("fold"))
            for key in ("filepath", "mask_path", "prediction_path"):
                if row.get(key):
                    row[key] = str((base / row[key]).resolve())
            rows[idx] = row
    if not rows:
        raise ValueError("Empty CSV")
    return rows


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=list(next(iter(rows.values()))), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows.values())
    return stream.getvalue().encode()


def digest(rows):
    return hashlib.sha256(csv_bytes(rows)).hexdigest()


def write_rows(rows, path, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = csv_bytes(rows)
    if not overwrite:
        with path.open("xb") as file:
            file.write(content)
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(content)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def check_groups(rows):
    owners = {}
    images = set()
    for row in rows.values():
        for key in ("volume_id", "group_id", "filepath"):
            value = row.get(key)
            if value and owners.setdefault((key, value), row["fold"]) != row["fold"]:
                raise ValueError(f"Cross-fold leakage: {key}={value}")
        if row.get("filepath"):
            item = (row["filepath"], row.get("slice_id", ""))
            if item in images:
                raise ValueError(f"Duplicate image/slice {item}")
            images.add(item)


def resolve_csv(data):
    path = data.get("fold_csv")
    if path == "auto":
        candidate = Path(data["data_dir"]) / "fold.csv"
        return candidate if candidate.is_file() else None
    return Path(path).expanduser() if path else None


def training_rows(data):
    path = resolve_csv(data)
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"Missing fold CSV: {path or data.get('data_dir')}. Set data.fold_csv=PATH or run python source/gen_fold.py first."
        )
    rows = read_rows(path, data.get("columns"), root=data.get("image_root"))
    check_groups(rows)
    if len({r["fold"] for r in rows.values()}) < 2:
        raise ValueError("Training requires at least two distinct folds")
    return rows


def freeze_manifest(cfg, rows, folds, root):
    """Record the same canonical assignments and evaluation policy for all fold jobs."""
    folders = [root, *(root / f"fold_{fold}" for fold in folds)]
    original = resolve_csv(cfg.data).resolve()
    if any(original == (folder / "fold.csv").resolve() for folder in folders):
        raise ValueError("Choose a run directory separate from the input CSV")
    size = cfg.data.image_size
    from omegaconf import OmegaConf

    settings = {
        "task": cfg.task,
        "num_classes": cfg.data.num_classes,
        "transforms": OmegaConf.to_container(cfg.data.transforms, resolve=True),
        "aggregation": cfg.aggregation,
        "top_k": cfg.top_k,
        "fold_sha256": digest(rows),
        "input_type": cfg.data.input_type,
        "image_size": list(size) if hasattr(size, "__iter__") else size,
    }
    metadata = json.dumps(settings, indent=2) + "\n"
    write_rows(rows, root / "fold.csv", overwrite=True)
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "evaluation.json").write_text(metadata, encoding="utf-8")


def write_table(path, rows, fields=None):
    """Write a report CSV without changing the canonical fold-manifest encoding."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


@dataclass
class Split:
    """Two views of the same pool and the metadata needed for strict resume."""

    train: "Dataset"
    valid: "Dataset"
    rows: dict
    fold: int | str
    input_type: str
    image_size: int | list | None
    external: bool

    def state_dict(self):
        return {
            "fold": self.fold,
            "fold_sha256": digest(self.rows),
            "input_type": self.input_type,
            "image_size": self.image_size,
        }

    def fingerprint(self, *, legacy=False):
        import torch

        checksum = hashlib.sha256(bytes.fromhex(digest(self.rows)))
        if self.external:
            paths = {r["filepath"] for r in self.rows.values()}
            if self.train.task == "segmentation":
                paths.update(row["mask_path"] for row in self.rows.values())
            for path in sorted(paths):
                with open(path, "rb") as stream:
                    checksum.update(hashlib.file_digest(stream, "sha256").digest())
        else:
            pool = self.train.dataset
            for tensor in (pool.data, pool.targets):
                checksum.update(tensor.contiguous().numpy())
            if legacy:
                # v0.7.0 included the official test tensors in the hash only.
                from torchvision.datasets import MNIST

                old = MNIST(pool.root, train=False)
                for tensor in (old.data, old.targets):
                    checksum.update(tensor.contiguous().numpy())
            for subset in (self.train, self.valid):
                checksum.update(len(subset).to_bytes(8, "little"))
                checksum.update(torch.as_tensor(subset.indices, dtype=torch.int64).numpy())
        return checksum.hexdigest()
