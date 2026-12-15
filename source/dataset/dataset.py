"""Read samples directly from fold.csv in manifest order."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra.utils import call as initialize
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from .io import digest, training_rows
from .transforms import (
    grayscale_transforms,
    resize_input,
    train_transform,
    valid_transform,
    validate_input,
)


class FoldDataset(Dataset):
    """Read classification images and integer labels in CSV order."""

    def __init__(self, rows, data, *, transform=None, pool=None, predict=False):
        self.records = list(rows.values())
        self.dataset = pool
        self.indices = list(rows)
        self.transform = None if isinstance(transform, v2.Identity) else transform
        self.predict = predict
        if pool is not None:
            for idx, row in rows.items():
                if (
                    type(idx) is not int
                    or not 0 <= idx < len(pool)
                    or (
                        row.get("target") not in (None, "")
                        and int(row["target"]) != int(pool.targets[idx])
                    )
                ):
                    raise ValueError(f"Unknown dataset ID or target mismatch: {idx}")
            return
        if not all(row.get("filepath") for row in self.records):
            raise ValueError("Expected a filepath for each image")
        validate_input(data)
        self.kind, self.size = data.input_type, data.image_size
        if not predict:
            self.labels = [self.target(row) for row in self.records]
        self.normalize = None
        if self.kind == "rgb":
            self.normalize = initialize(data.transforms.rgb, _convert_="all")
        elif self.kind != "3d":
            self.grayscale = grayscale_transforms(data.transforms)
        self.context = {}
        if self.kind == "2.5d":
            self.context = neighbors(self.records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self.dataset is not None:
            x, y = self.dataset[self.indices[index]]
        else:
            row = self.records[index]
            x = resize_input(self.read(row), self.size, self.normalize)
            if self.predict:
                return self.transform(x) if self.transform else x
            y = self.labels[index]
        return self.transform(x, y) if self.transform else (x, y)

    def target(self, row):
        label = row.get("target")
        if label in (None, ""):
            label = row.get("volume_target")
        if label in (None, ""):
            raise ValueError("Missing target for sample " + str(row["sample_id"]))
        return int(label)

    def read(self, row):
        if self.kind == "rgb":
            with Image.open(row["filepath"]) as image:
                return F.to_dtype(F.to_image(image.convert("RGB")), torch.float32, scale=True)

        if self.kind == "3d":
            return torch.from_numpy(volume(row))[None]
        channels = []
        for sample in self.context.get(row["sample_id"], (row,)):
            image = plane(sample)
            if image.dtype != np.uint8:
                image = image.astype(np.float32)
            channels.append(self.grayscale(image).float())
        return torch.cat(channels) if self.context else channels[0]


def dataset_constructor(data, rows, *, predict=False):
    """Bind the example dataset's optional indexed source only when it is selected."""
    dataset = initialize(data.dataset, _partial_=True)
    if dataset.func is not FoldDataset:
        return dataset
    pool = None
    if not predict and not any(row.get("filepath") for row in rows.values()):
        pool = initialize(data.indexed_dataset, _partial_=True)(
            data.data_dir, train=True, transform=grayscale_transforms(data.transforms)
        )
    return partial(dataset, data=data, pool=pool)


def build_datasets(data, fold, rows=None, *, manifest_hash=None):
    if rows is None:
        rows = training_rows(data)
    train, valid = {}, {}
    for idx, row in rows.items():
        subset = valid if row["fold"] == fold else train
        subset[idx] = row
    if not train or not valid:
        raise ValueError(f"Empty training or validation set for fold {fold}")

    dataset = dataset_constructor(data, rows)
    size = data.image_size
    return SimpleNamespace(
        train=dataset(train, transform=train_transform(data.transforms)),
        valid=dataset(valid, transform=valid_transform(data.transforms)),
        train_records=list(train.values()),
        valid_records=list(valid.values()),
        rows=rows,
        metadata={
            "fold": fold,
            "fold_sha256": manifest_hash or digest(rows),
            "input_type": data.input_type,
            "image_size": list(size) if hasattr(size, "__iter__") else size,
        },
    )


def volume(row):
    path = Path(row["filepath"])
    if path.name.lower().endswith((".nii", ".nii.gz")):
        import nibabel as nib

        array = nib.load(path).get_fdata(dtype=np.float32).transpose(2, 1, 0)
    else:
        array = np.load(path, allow_pickle=False)
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D volume: {path}")
    return np.ascontiguousarray(array, dtype=np.float32)


def plane(row):
    path = Path(row["filepath"])
    if path.suffix.lower() == ".npy":
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.ndim == 2:
            return np.array(data)
        return np.array(data[int(row["slice_id"])])
    if path.name.lower().endswith((".nii", ".nii.gz")):
        return volume(row)[int(row["slice_id"])]
    with Image.open(path) as image:
        return np.array(image.convert("L"))


def stacks(records):
    groups = {}
    for row in records:
        groups.setdefault(row["volume_id"], []).append(row)
    for key, group in groups.items():
        group.sort(key=lambda r: int(r["slice_id"]))
        if len({int(r["slice_id"]) for r in group}) != len(group):
            raise ValueError(f"Duplicate slice_id in {key}")
        if len({r.get("fold") for r in group}) > 1:
            raise ValueError(f"Volume {key} crosses folds")
    return groups


def neighbors(records):
    result = {}
    for group in stacks(records).values():
        padded = [group[0], *group, group[-1]]
        for i, row in enumerate(group):
            result[row["sample_id"]] = padded[i : i + 3]
    return result
