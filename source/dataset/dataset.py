"""Build native PyTorch subsets from a frozen CSV, without generating assignments."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Subset
from torchvision.datasets import MNIST

from .components.images import CSVImages
from .components.manifest import digest, training_rows
from .components.spatial import SpatialImages
from .components.transforms import augmentation, mnist_transforms


@dataclass
class Split:
    """Two views of the same pool and the metadata needed for strict resume."""

    train: Subset
    valid: Subset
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
            if getattr(self.train.dataset, "task", None) == "segmentation":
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
                old = MNIST(pool.root, train=False)
                for tensor in (old.data, old.targets):
                    checksum.update(tensor.contiguous().numpy())
            for subset in (self.train, self.valid):
                checksum.update(len(subset).to_bytes(8, "little"))
                checksum.update(torch.as_tensor(subset.indices, dtype=torch.int64).numpy())
        return checksum.hexdigest()


class TrainSubset(Subset):
    """Apply paired transforms only to training samples, including batched indexing."""

    def __init__(self, pool, indices, transform):
        super().__init__(pool, indices)
        self.transform = transform

    def __getitem__(self, index):
        x, y = super().__getitem__(index)
        return self.transform(x, y)

    def __getitems__(self, indices):
        return [self[i] for i in indices]


def build_datasets(data, fold, rows=None):
    if rows is None:
        rows = training_rows(data)
    external = any(r.get("filepath") for r in rows.values())
    if external:
        for row in rows.values():
            if not row.get("filepath") or not Path(row["filepath"]).is_file():
                raise ValueError(f"Missing input image: {row.get('filepath')}")
        if data.task in ("segmentation", "detection"):
            pool = SpatialImages(rows, data)
        else:
            pool = CSVImages(
                rows, data.input_type, data.image_size, data.task, transforms=data.transforms
            )
    else:
        if data.task not in ("classification", "regression"):
            raise ValueError("Segmentation and detection require a filepath column")
        pool = MNIST(data.data_dir, train=True, transform=mnist_transforms(data.transforms))
    train, valid, held = [], [], []
    for pos, (idx, row) in enumerate(rows.items()):
        if not external and (
            type(idx) is not int
            or not 0 <= idx < len(pool)
            or (str(row.get("target", "")) and int(row["target"]) != int(pool.targets[idx]))
        ):
            raise ValueError(f"Unknown MNIST ID or target mismatch: {idx}")
        index = pos if external else idx
        if row["fold"] == fold:
            valid.append(index)
            held.append(row)
        else:
            train.append(index)
    if not valid or not train:
        raise ValueError(f"Empty training or validation set for fold {fold}")
    validation = Subset(pool, valid)
    validation.records = held
    size = data.image_size
    aug = augmentation(data.transforms)
    return Split(
        TrainSubset(pool, train, aug) if aug else Subset(pool, train),
        validation,
        rows,
        fold,
        data.input_type,
        list(size) if hasattr(size, "__iter__") else size,
        external,
    )
