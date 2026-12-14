"""Canonical CSV contract shared by training, OOF, inference and review."""

import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path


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
