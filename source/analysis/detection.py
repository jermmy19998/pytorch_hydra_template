"""Convert pixel XYXY boxes to normalized FiftyOne detections."""

import json

import torch
from PIL import Image
from torchvision.ops import box_convert


def labels(fo, row):
    with Image.open(row["filepath"]) as image:
        scale = torch.tensor(image.size * 2)

    def detections(prefix):
        boxes = torch.tensor(json.loads(row[prefix + "boxes"]), dtype=torch.float64).reshape(-1, 4)
        boxes = box_convert(boxes, "xyxy", "xywh") / scale
        classes = json.loads(row[prefix + "labels"])
        scores = json.loads(row["pred_scores"]) if prefix else [None] * len(boxes)
        return fo.Detections(
            detections=[
                fo.Detection(label=str(label), confidence=score, bounding_box=box)
                for box, label, score in zip(boxes.tolist(), classes, scores, strict=True)
            ]
        )

    return detections(""), detections("pred_")


def evaluate(dataset, settings):
    return dataset.evaluate_detections("prediction", gt_field="ground_truth", eval_key="oof")


def error_view(dataset):
    from fiftyone import ViewField as F

    mistakes = F("oof_fp") + F("oof_fn")
    return dataset.match(mistakes > 0).sort_by(mistakes, reverse=True)
