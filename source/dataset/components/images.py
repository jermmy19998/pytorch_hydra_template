"""Image and volume readers. Scalar volumes use depth, height, width order."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

from .transforms import mnist_transforms, normalization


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


class CSVImages(Dataset):
    def __init__(
        self, rows, kind="2d", size=28, task="classification", predict=False, transforms=None
    ):
        self.rows = list(rows.values())
        self.kind, self.size, self.task, self.predict = kind, size, task, predict
        if kind not in ("2d", "2.5d", "3d", "rgb"):
            raise ValueError("Expected 2d, rgb, 2.5d or 3d")
        if (
            size is not None
            and not (type(size) is int and size > 0)
            and not (
                kind == "3d"
                and hasattr(size, "__len__")
                and len(size) == 3
                and all(type(v) is int and v > 0 for v in size)
            )
        ):
            raise ValueError("image_size must be positive, null, or [D,H,W] for 3d")
        self.transform = mnist_transforms(transforms)
        self.rgb_norm = normalization(transforms, rgb=True) if transforms else torch.nn.Identity()
        self.context = {}
        if kind == "2.5d":
            for items in stacks(self.rows).values():
                for i, r in enumerate(items):
                    self.context[r["sample_id"]] = (
                        items[max(0, i - 1)],
                        r,
                        items[min(i + 1, len(items) - 1)],
                    )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.kind == "3d":
            if str(row.get("slice_id", "")):
                raise ValueError("3d uses one row per volume, not one row per slice")
            array = read_array(row["filepath"])
            if array.ndim != 3:
                raise ValueError("Expected a D,H,W volume")
            x = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))[None]
        elif self.kind == "rgb":
            with Image.open(row["filepath"]) as image:
                x = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255
        else:
            channels = []
            for sample in self.context.get(row["sample_id"], [row]):
                image = plane(sample)
                if image.dtype != np.uint8:
                    image = image.astype(np.float32)
                channels.append(self.transform(image.copy()).float())
            x = torch.cat(channels)
        if self.size and x.ndim == 3:
            x = F.interpolate(
                x[None], size=(self.size, self.size), mode="bilinear", align_corners=False
            )[0]
        if self.size and x.ndim == 4:
            shape = (self.size,) * 3 if type(self.size) is int else tuple(self.size)
            x = F.interpolate(x[None], size=shape, mode="trilinear", align_corners=False)[0]
        if self.kind == "rgb":
            x = self.rgb_norm(x)
        if self.predict:
            return x
        label = row.get("target")
        if label in (None, ""):
            label = row["volume_target"]
        return x, float(label) if self.task == "regression" else int(label)
