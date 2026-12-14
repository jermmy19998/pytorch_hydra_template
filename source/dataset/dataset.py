"""Read samples directly from fold.csv in manifest order."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import ListConfig
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import MNIST
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from .io import digest, neighbors, plane, sort_key, training_rows, volume
from .transforms import (
    mnist_transforms,
    normalization,
    resize_input,
    train_transform,
    valid_transform,
    validate_input,
)


class FoldDataset(Dataset):
    """Read classification images and integer labels in CSV order."""

    def __init__(self, rows, data, *, transform=None, mnist=None, predict=False):
        self.records = list(rows.values())
        self.dataset = mnist
        self.indices = list(rows)
        self.transform = None if isinstance(transform, v2.Identity) else transform
        self.predict = predict
        if mnist is not None:
            return
        validate_input(data)
        self.kind, self.size = data.input_type, data.image_size
        if not predict:
            self.labels = [self.target(row) for row in self.records]
        self.normalize = normalization(data.transforms, rgb=True)
        self.grayscale = mnist_transforms(data.transforms)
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
                return x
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


@dataclass
class Split:
    """Two views of the same pool and the metadata needed for strict resume."""

    train: Dataset
    valid: Dataset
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
        checksum = hashlib.sha256(bytes.fromhex(digest(self.rows)))
        if self.external:
            paths = {r["filepath"] for r in self.rows.values()}
            for path in sorted(paths):
                with open(path, "rb") as stream:
                    checksum.update(hashlib.file_digest(stream, "sha256").digest())
        else:
            pool = self.train.dataset
            for tensor in (pool.data, pool.targets):
                checksum.update(tensor.contiguous().numpy())
            if legacy:
                # v0.7.0 included the official test tensors in the hash only.
                old = MNIST(pool.root, train=False)
                for tensor in (old.data, old.targets):
                    checksum.update(tensor.contiguous().numpy())
            for subset in (self.train, self.valid):
                checksum.update(len(subset).to_bytes(8, "little"))
                checksum.update(torch.as_tensor(subset.indices, dtype=torch.int64).numpy())
        return checksum.hexdigest()


def build_datasets(data, fold, rows=None):
    if rows is None:
        rows = training_rows(data)
    mnist = None
    if any(row.get("filepath") for row in rows.values()):
        for row in rows.values():
            if not row.get("filepath") or not Path(row["filepath"]).is_file():
                raise ValueError(f"Missing input image: {row.get('filepath')}")
    else:
        mnist = MNIST(data.data_dir, train=True, transform=mnist_transforms(data.transforms))
        for idx, row in rows.items():
            if (
                type(idx) is not int
                or not 0 <= idx < len(mnist)
                or (str(row.get("target", "")) and int(row["target"]) != int(mnist.targets[idx]))
            ):
                raise ValueError(f"Unknown MNIST ID or target mismatch: {idx}")
    train, valid = {}, {}
    for pos, (idx, row) in enumerate(rows.items()):
        subset = valid if row["fold"] == fold else train
        subset[idx if mnist is not None else pos] = row
    if not train or not valid:
        raise ValueError(f"Empty training or validation set for fold {fold}")
    size = data.image_size
    return Split(
        FoldDataset(train, data, transform=train_transform(data.transforms), mnist=mnist),
        FoldDataset(valid, data, transform=valid_transform(data.transforms), mnist=mnist),
        rows,
        fold,
        data.input_type,
        list(size) if hasattr(size, "__iter__") else size,
        mnist is None,
    )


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
