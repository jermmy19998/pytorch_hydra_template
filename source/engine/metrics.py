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


def loss_meter(device, task="classification"):
    return RegressionMetrics(device) if task == "regression" else ClassificationMetrics(device)
