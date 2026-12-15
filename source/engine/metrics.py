"""Per-epoch TorchMetrics state, isolated from mid-epoch validation."""

from torchmetrics import MeanMetric, MetricCollection
from torchmetrics.classification import MulticlassAccuracy


def epoch_metrics(device, metrics, *, distributed=False):
    components = (
        {"acc": MulticlassAccuracy(average="micro", sync_on_compute=distributed)}
        if metrics is None
        else {name: create(sync_on_compute=distributed) for name, create in metrics.items()}
    )
    scores = MetricCollection(components).to(device)
    loss = MeanMetric(sync_on_compute=distributed, nan_strategy="disable").to(device)
    return loss, scores


def compute_scores(loss, metrics):
    if not loss.update_called:
        raise ValueError("No samples in epoch")
    return {"loss": loss.compute().item(), **{k: v.item() for k, v in metrics.compute().items()}}
