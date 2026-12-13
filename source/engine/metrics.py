"""Sample-weighted classification and regression metrics, including uneven DDP evaluation shards."""

import torch
from torch import distributed as dist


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
        totals = self.totals.clone()
        if sync_dist and dist.is_initialized():
            dist.all_reduce(totals)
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
        errors = predictions.float().reshape(-1) - targets.float().reshape(-1)
        count = targets.numel()
        self.totals[0] += loss.detach().float() * count
        self.totals[1] += errors.abs().sum()
        self.totals[2] += errors.square().sum()
        self.totals[3] += count

    def compute(self, *, sync_dist=True):
        totals = self.totals.clone()
        if sync_dist and dist.is_initialized():
            dist.all_reduce(totals)
        loss, absolute, squared, count = totals.tolist()
        if not count:
            raise ValueError("No samples in epoch")
        return {"loss": loss / count, "mae": absolute / count, "rmse": (squared / count) ** 0.5}


def loss_meter(device, task="classification", num_classes=2):
    from .tasks import TASKS

    options = {"num_classes": num_classes} if task == "segmentation" else {}
    return TASKS[task].meter(device, **options)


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
        totals, counts = self.totals.clone(), self.counts.clone()
        if sync_dist and dist.is_initialized():
            dist.all_reduce(totals)
            dist.all_reduce(counts)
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
                tuple({k: v.tolist() for k, v in item.items()} for item in (pred, gt))
            )

    def compute(self, *, sync_dist=True):
        totals = self.totals.clone()
        distributed = sync_dist and dist.is_initialized()
        if distributed:
            dist.all_reduce(totals)
        if totals[1]:
            return {"loss": float(totals[0] / totals[1])}
        pairs = self.pairs
        if distributed:
            with torch.inference_mode(False):
                shards = [None] * dist.get_world_size()
                dist.all_gather_object(shards, pairs)
            pairs = [item for shard in shards for item in shard]
        return coco_scores(pairs)


def coco_scores(pairs):
    """Pass original pixel-space boxes to the official COCO evaluator."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from torchvision.ops import box_convert

    annotations, results = [], []
    for i, (pred, truth) in enumerate(pairs):
        for record, items in ((pred, results), (truth, annotations)):
            xywh = box_convert(torch.tensor(record["boxes"]).reshape(-1, 4), "xyxy", "xywh")
            for j, (box, label) in enumerate(zip(xywh.tolist(), record["labels"], strict=True)):
                item = {
                    "image_id": i,
                    "category_id": label,
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                    "id": len(items) + 1,
                }
                if "scores" in record:
                    item["score"] = record["scores"][j]
                items.append(item)
    if not annotations:
        raise ValueError("COCO AP requires at least one annotated object in the validation set")
    if not results:
        return {"map": 0.0, "map50": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = {
            "images": [{"id": i} for i in range(len(pairs))],
            "annotations": annotations,
            "categories": [
                {"id": label} for label in sorted({a["category_id"] for a in annotations})
            ],
        }
        truth.createIndex()
        evaluator = COCOeval(truth, truth.loadRes(results), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {"map": float(evaluator.stats[0]), "map50": float(evaluator.stats[1])}
