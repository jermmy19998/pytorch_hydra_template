"""Read samples directly from fold.csv in manifest order."""

import random
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from configs import instantiate

from .io import digest, training_rows
from .transforms import train_transform, valid_transform


class FoldDataset(Dataset):
    """Read classification images and integer labels in CSV order."""

    def __init__(self, rows, data, *, transform, pool=None, predict=False):
        if data.input_type not in ("2d", "rgb"):
            raise ValueError("FoldDataset expects data.input_type=2d or rgb")
        self.mode = "RGB" if data.input_type == "rgb" else "L"
        self.dataset = pool
        self.transform = transform
        self.predict = predict
        if rows is None:
            self.indices = range(len(pool))
            return
        self.records = list(rows.values())
        self.indices = list(rows)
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
        if not predict:
            self.labels = [self.target(row) for row in self.records]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if self.dataset is not None:
            image, y = self.dataset[self.indices[index]]
            image = np.array(image)
        else:
            image = self.read(self.records[index])
            if not self.predict:
                y = self.labels[index]

        # Use the worker's Python RNG, restored by checkpoints for single-process loaders.
        seed = random.getrandbits(64)
        self.transform.set_random_state(np.random.default_rng(seed), random.Random(seed))
        x = self.transform(image=image)["image"]
        return x if self.predict else (x, y)

    def target(self, row):
        label = row.get("target")
        if label in (None, ""):
            label = row.get("volume_target")
        if label in (None, ""):
            raise ValueError("Missing target for sample " + str(row["sample_id"]))
        return int(label)

    def read(self, row):
        path = Path(row["filepath"])
        if path.suffix.lower() == ".npy":
            image = np.load(path, allow_pickle=False)
            if image.ndim != 2:
                raise ValueError(f"Expected a 2D array in {path}")
            return image if image.dtype == np.uint8 else image.astype(np.float32, copy=False)
        with Image.open(path) as image:
            return np.array(image.convert(self.mode))


def dataset_constructor(data, rows, *, predict=False):
    """Bind the example dataset's optional indexed source only when it is selected."""
    dataset = instantiate(data.dataset, _partial_=True)
    if dataset.func is not FoldDataset:
        return dataset
    pool = None
    if not predict and not any(row.get("filepath") for row in rows.values()):
        if not data.get("indexed_dataset"):
            raise ValueError("Provide filepath in the CSV or configure data.indexed_dataset")
        pool = instantiate(data.indexed_dataset, _partial_=True)(data.data_dir, train=True)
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
