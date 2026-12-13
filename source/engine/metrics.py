"""Sample-weighted classification metrics, including uneven DDP evaluation shards."""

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
