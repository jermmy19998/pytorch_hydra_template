"""Read CSV manifests, images and volumes; preserve canonical fold encoding."""

import csv
import hashlib
import io
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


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


def read_rows(path, columns=None, *, require_fold=True, root=None, originals=None):
    """Parse canonical rows, optionally retaining untouched CSV fields by sample ID."""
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
            if row.get("filepath"):
                row["filepath"] = str((base / row["filepath"]).resolve())
            rows[idx] = row
            if originals is not None:
                originals[idx] = raw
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


def write_table(path, rows, fields=None):
    """Write a report CSV without changing the canonical fold-manifest encoding."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_array(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    elif path.name.lower().endswith((".nii", ".nii.gz")):
        import nibabel as nib

        array = nib.as_closest_canonical(nib.load(str(path))).get_fdata(dtype=np.float32).T
    else:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) > 1:
                raise ValueError("Use NPY or NIfTI for multi-frame data")
            array = np.array(image)
            if array.ndim != 2:
                raise ValueError("Expected a single-channel image or mask")
    if array.ndim not in (2, 3) or not array.size or not np.isfinite(array).all():
        raise ValueError(f"Invalid image or volume {path}")
    return array


def plane(row):
    path = Path(row["filepath"])
    if path.name.lower().endswith((".npy", ".nii", ".nii.gz")):
        image = read_array(path)
        if image.ndim == 3:
            if not str(row.get("slice_id", "")):
                raise ValueError("Set data.input_type=3d for volumes or provide slice_id")
            z = int(row["slice_id"])
            if not 0 <= z < len(image):
                raise ValueError("slice_id out of bounds")
            image = image[z]
        return image
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) > 1:
            raise ValueError("Use NPY or NIfTI for multi-frame data")
        if image.mode in ("I", "I;16", "I;16B", "F"):
            return np.array(image, dtype=np.float32)
        return np.array(image.convert("L"))


def stacks(rows):
    groups = defaultdict(list)
    for row in rows:
        if not row.get("volume_id") or str(row.get("slice_id", "")) == "":
            raise ValueError("Expected volume_id and slice_id")
        groups[row["volume_id"]].append(row)
    for key, items in groups.items():
        items.sort(key=lambda r: int(r["slice_id"]))
        if len({int(r["slice_id"]) for r in items}) != len(items):
            raise ValueError(f"Duplicate slice_id in {key}")
        if len({r.get("fold") for r in items}) != 1:
            raise ValueError(f"Volume {key} crosses folds")
    return groups


def neighbors(rows):
    context = {}
    for items in stacks(rows).values():
        padded = [items[0], *items, items[-1]]
        for i, row in enumerate(items):
            context[row["sample_id"]] = padded[i : i + 3]
    return context


def volume(row):
    if str(row.get("slice_id", "")):
        raise ValueError("3d uses one row per volume, not one row per slice")
    array = read_array(row["filepath"])
    if array.ndim != 3:
        raise ValueError("Expected a D,H,W volume")
    return np.ascontiguousarray(array, dtype=np.float32)
