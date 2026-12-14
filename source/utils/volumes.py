"""Read single-channel images, adjacent slices and volumes for FoldDataset."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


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
