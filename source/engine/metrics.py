"""Task metrics with support for uneven DDP evaluation shards."""

import torch
from more_itertools import flatten
from torch import distributed as dist
from torch.nn import functional as F


def _reduced(values, sync_dist):
    """Reduce a copy so repeated compute calls never double-count samples."""
    if not sync_dist or not dist.is_initialized():
        return values
    result = values.clone()
    dist.all_reduce(result)
    return result


class ClassificationMetrics:
    def __init__(self, device):
        self.totals = torch.zeros(3, device=device)

    @torch.no_grad()
    def update(self, loss, predictions, targets):
        if predictions.ndim > targets.ndim:
            predictions = predictions.argmax(dim=1)
        self.totals[0] += loss.detach().float() * targets.numel()
        self.totals[1] += (predictions == targets).sum()
        self.totals[2] += targets.numel()

    def compute(self, *, sync_dist=True):
        totals = _reduced(self.totals, sync_dist)
        loss, correct, count = totals.tolist()
        if not count:
            raise ValueError("No samples in epoch")
        return {"loss": loss / count, "acc": correct / count}


class RegressionMetrics:
    """Reduce absolute and squared errors globally before computing RMSE."""

    def __init__(self, device):
        self.totals = torch.zeros(4, device=device)

    @torch.no_grad()
    def update(self, loss, predictions, targets):
        pred, truth = predictions.float().reshape(-1), targets.float().reshape(-1)
        count = targets.numel()
        self.totals[0] += loss.detach().float() * count
        self.totals[1] += F.l1_loss(pred, truth, reduction="sum")
        self.totals[2] += F.mse_loss(pred, truth, reduction="sum")
        self.totals[3] += count

    def compute(self, *, sync_dist=True):
        totals = _reduced(self.totals, sync_dist)
        loss, absolute, squared, count = totals.tolist()
        if not count:
            raise ValueError("No samples in epoch")
        return {"loss": loss / count, "mae": absolute / count, "rmse": (squared / count) ** 0.5}


class SegmentationMetrics:
    """Foreground macro Dice and IoU from global class counts, excluding absent classes."""

    def __init__(self, device, num_classes=2):
        self.classes = num_classes
        self.counts = torch.zeros((3, num_classes), device=device, dtype=torch.int64)
        self.totals = torch.zeros(2, device=device, dtype=torch.float64)

    @torch.no_grad()
    def update(self, loss, logits, targets):
        if logits.shape[1] != self.classes:
            raise ValueError("Set metric.meter.num_classes to match the segmentation head")
        pred = logits.argmax(1)
        for counter, values in zip(
            self.counts, (pred, targets, pred[pred == targets]), strict=True
        ):
            counter.add_(torch.bincount(values.flatten(), minlength=self.classes))
        self.totals[0] += loss.detach() * targets.numel()
        self.totals[1] += targets.numel()

    def compute(self, *, sync_dist=True):
        totals = _reduced(self.totals, sync_dist)
        counts = _reduced(self.counts, sync_dist)
        pred, truth, tp = counts[:, 1:].double()
        size = pred + truth
        present = size > 0
        if not totals[1]:
            raise ValueError("No segmentation samples")
        return {
            "loss": float(totals[0] / totals[1]),
            "dice": float((2 * tp[present] / size[present]).mean()) if present.any() else 1.0,
            "iou": float((tp[present] / (size - tp)[present]).mean()) if present.any() else 1.0,
        }


class DetectionMetrics:
    """Torchvision supplies training losses or evaluation boxes, never both at once."""

    def __init__(self, device):
        self.totals = torch.zeros(2, device=device)
        self.pairs = []

    @torch.no_grad()
    def update(self, loss, predictions, targets):
        if loss is not None:
            self.totals[0] += loss.detach() * len(targets)
            self.totals[1] += len(targets)
            return
        for pred, gt in zip(predictions, targets, strict=True):
            self.pairs.append(
                tuple({k: v.detach().cpu() for k, v in item.items()} for item in (pred, gt))
            )

    def compute(self, *, sync_dist=True):
        distributed = sync_dist and dist.is_initialized()
        totals = _reduced(self.totals, distributed)
        if totals[1]:
            return {"loss": float(totals[0] / totals[1])}
        pairs = self.pairs
        if distributed:
            with torch.inference_mode(False):
                shards = [None] * dist.get_world_size()
                dist.all_gather_object(shards, pairs)
            pairs = list(flatten(shards))
        return coco_scores(pairs)


def coco_scores(pairs):
    """Evaluate already gathered XYXY boxes without a second distributed sync."""
    from pycocotools.cocoeval import Params
    from torchmetrics.detection import MeanAveragePrecision

    if not any(len(gt["labels"]) for _, gt in pairs):
        raise ValueError("COCO AP requires at least one annotated object in the validation set")
    if not any(len(pred["labels"]) for pred, _ in pairs):
        return {"map": 0.0, "map50": 0.0}

    def tensors(item):
        result = {
            "boxes": torch.as_tensor(item["boxes"], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(item["labels"], dtype=torch.long),
        }
        if "scores" in item:
            result["scores"] = torch.as_tensor(item["scores"], dtype=torch.float32)
        return result

    # Keep COCO's float64 thresholds: rounding e.g. 0.60 changes recall bins.
    coco = Params("bbox")
    metric = MeanAveragePrecision(
        iou_thresholds=coco.iouThrs.tolist(),
        rec_thresholds=coco.recThrs.tolist(),
        sync_on_compute=False,
    )
    predictions, targets = zip(*pairs, strict=True)
    metric.update(list(map(tensors, predictions)), list(map(tensors, targets)))
    scores = metric.compute()
    return {"map": float(scores["map"]), "map50": float(scores["map_50"])}


METERS = {
    "classification": ClassificationMetrics,
    "regression": RegressionMetrics,
    "segmentation": SegmentationMetrics,
    "detection": DetectionMetrics,
}


def loss_meter(device, task="classification", num_classes=2):
    options = {"num_classes": num_classes} if task == "segmentation" else {}
    return METERS[task](device, **options)


def build_meter(config, task):
    """Return a factory that creates a fresh metric accumulator for each epoch."""
    from hydra.utils import call as initialize

    target = config._target_
    known = {f"{cls.__module__}.{cls.__name__}": name for name, cls in METERS.items()}
    if known.get(target, task) != task or (
        task == "detection" and target == f"{__name__}.loss_meter"
    ):
        raise ValueError(f"Incompatible metric for task={task}: {target}")
    return initialize(config)
