"""Read samples directly from fold.csv in manifest order."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import MNIST
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from source.folds import Split, training_rows

from .transforms import (
    mnist_transforms,
    normalization,
    resize_input,
    train_transform,
    valid_transform,
    validate_input,
)


class FoldDataset(Dataset):
    """Share input loading and paired augmentation across tasks."""

    collate_fn = None
    predict_collate = None
    drop_singleton = True
    target = None

    def __init__(self, rows, data, *, transform=None, mnist=None, predict=False):
        self.records = list(rows.values())
        self.dataset = mnist
        self.indices = list(rows)
        self.transform = None if isinstance(transform, v2.Identity) else transform
        self.task = data.task
        self.predict = predict
        if mnist is not None:
            return
        validate_input(data)
        self.kind, self.size = data.input_type, data.image_size
        self.classes = data.num_classes
        if not predict and self.target is not None:
            self.labels = [self.target(row) for row in self.records]
        self.normalize = normalization(data.transforms, rgb=True)
        self.grayscale = mnist_transforms(data.transforms)
        self.context = {}
        if self.kind == "2.5d":
            from source.utils.volumes import neighbors

            self.context = neighbors(self.records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self.dataset is not None:
            x, y = self.dataset[self.indices[index]]
        else:
            row = self.records[index]
            sample = self.prepare(row, self.read(row), index)
            if self.predict:
                return sample
            x, y = sample
        return self.transform(x, y) if self.transform else (x, y)

    def prepare(self, row, image, index):
        x = resize_input(image, self.size, self.normalize)
        return x if self.predict else (x, self.labels[index])

    @staticmethod
    def label(row):
        label = row.get("target")
        if label in (None, ""):
            label = row.get("volume_target")
        if label in (None, ""):
            raise ValueError("Missing target for sample " + str(row["sample_id"]))
        return label

    def read(self, row):
        if self.kind == "rgb":
            with Image.open(row["filepath"]) as image:
                return F.to_dtype(F.to_image(image.convert("RGB")), torch.float32, scale=True)
        from source.utils.volumes import plane, volume

        if self.kind == "3d":
            return torch.from_numpy(volume(row))[None]
        channels = []
        for sample in self.context.get(row["sample_id"], (row,)):
            image = plane(sample)
            if image.dtype != np.uint8:
                image = image.astype(np.float32)
            channels.append(self.grayscale(image).float())
        return torch.cat(channels) if self.context else channels[0]


def dataset_class(task):
    from .classification_dataset import ClassificationDataset
    from .detection_dataset import DetectionDataset
    from .regression_dataset import RegressionDataset
    from .segmentation_dataset import SegmentationDataset

    return {
        "classification": ClassificationDataset,
        "regression": RegressionDataset,
        "segmentation": SegmentationDataset,
        "detection": DetectionDataset,
    }[task]


def build_datasets(data, fold, rows=None):
    dataset = dataset_class(data.task)
    if rows is None:
        rows = training_rows(data)
    mnist = None
    if any(row.get("filepath") for row in rows.values()):
        for row in rows.values():
            if not row.get("filepath") or not Path(row["filepath"]).is_file():
                raise ValueError(f"Missing input image: {row.get('filepath')}")
    else:
        if data.task not in ("classification", "regression"):
            raise ValueError("Segmentation and detection require a filepath column")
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
        dataset(train, data, transform=train_transform(data.transforms), mnist=mnist),
        dataset(valid, data, transform=valid_transform(data.transforms), mnist=mnist),
        rows,
        fold,
        data.input_type,
        list(size) if hasattr(size, "__iter__") else size,
        mnist is None,
    )
