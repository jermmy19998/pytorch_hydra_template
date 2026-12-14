"""Classification metrics with support for uneven DDP evaluation shards."""

import torch
from torch import distributed as dist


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


def build_meter(config):
    """Create a fresh accumulator per epoch."""
    from hydra.utils import call as initialize

    return initialize(config)
