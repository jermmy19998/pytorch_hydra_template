"""One CSV row per RGB image; masks and boxes use original image coordinates."""

import json

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from .transforms import normalization


def boxes(row, size, classes):
    boxes = torch.tensor(json.loads(row["boxes"]), dtype=torch.float32)
    labels = torch.tensor(json.loads(row["labels"]))
    if boxes.shape == (0,):
        boxes = boxes.reshape(0, 4)
    if labels.ndim != 1 or boxes.shape != (len(labels), 4) or not torch.isfinite(boxes).all():
        raise ValueError("Each box needs four finite XYXY coordinates and one label")
    height, width = size
    if (
        (boxes < 0).any()
        or (boxes[:, 2:] <= boxes[:, :2]).any()
        or (boxes[:, 2:] > torch.tensor([width, height])).any()
    ):
        raise ValueError("Invalid or out-of-bounds XYXY box")
    if labels.numel() and (
        labels.dtype != torch.int64 or labels.min() < 1 or labels.max() >= classes
    ):
        raise ValueError("Object labels must be integers in [1, num_classes)")
    return {
        "boxes": tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=size),
        "labels": labels.long(),
    }


def mask(row, size, classes):
    with Image.open(row["mask_path"]) as source:
        y = F.pil_to_tensor(source)
    if y.shape != (1, *size):
        raise ValueError("Expected a single-channel class-ID mask aligned to the RGB image")
    y = y[0].long()
    if y.min() < 0 or y.max() >= classes:
        raise ValueError("Mask class IDs must be in [0, num_classes)")
    return tv_tensors.Mask(y)


class SpatialImages(Dataset):
    def __init__(self, rows, data, predict=False):
        self.rows = list(rows.values())
        self.task = data.task
        self.classes = data.num_classes
        self.predict = predict
        if (
            type(self.classes) is not int
            or not 2 <= self.classes <= 65536
            or data.input_type != "rgb"
            or type(data.image_size) is not int
            or data.image_size < 64
        ):
            raise ValueError(
                "Spatial tasks require RGB, image_size >= 64 and 2 to 65536 classes including background"
            )
        self.reader = {"segmentation": mask, "detection": boxes}[data.task]
        self.resize = None
        self.normalize = torch.nn.Identity()
        if data.task == "segmentation":
            self.resize = v2.Resize((data.image_size, data.image_size), antialias=True)
            self.normalize = normalization(data.transforms, rgb=True)
        elif data.transforms.rgb_mean is not None or data.transforms.rgb_std is not None:
            raise ValueError("Faster R-CNN normalizes RGB internally; do not normalize twice")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["filepath"]) as image:
            x = F.to_image(image.convert("RGB"))
        x = F.to_dtype(x, torch.float32, scale=True)
        if self.predict:
            return self.normalize(self.resize(x) if self.resize else x)
        y = self.reader(row, tuple(x.shape[-2:]), self.classes)
        if self.resize:
            x, y = self.resize(x, y)
        return self.normalize(x), y


def detection_collate(batch):
    images, targets = zip(*batch, strict=True)
    return list(images), list(targets)
