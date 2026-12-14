"""Read variable-sized images and XYXY annotations."""

import json

import torch
from torchvision import tv_tensors

from .dataset import FoldDataset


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


class DetectionDataset(FoldDataset):
    drop_singleton = False
    predict_collate = list

    @staticmethod
    def collate_fn(batch):
        images, targets = zip(*batch, strict=True)
        return list(images), list(targets)

    def prepare(self, row, image, index):
        if self.predict:
            return image
        return image, boxes(row, image.shape[-2:], self.classes)
