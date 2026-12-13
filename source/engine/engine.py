"""Plain PyTorch classification loops. No Hydra, callbacks or experiment setup required."""

import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .metrics import ClassificationMetrics


def _forward_batch(model, batch, criterion, device, amp_dtype, metrics):
    """Keep preprocessing, loss and metric computation identical across splits."""
    images, targets = batch
    images = images.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model(images)
        loss = criterion(logits, targets)
    metrics.update(loss, logits, targets)
    return loss, logits, targets


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    *,
    scaler=None,
    amp_dtype=None,
    max_grad_norm=None,
    on_batch_end=None,
    meter=ClassificationMetrics,
):
    """Train once over loader. An optional hook may request an early stop."""
    model.train()
    device = torch.device(device)
    metrics = meter(device)
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

    for step, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = _forward_batch(model, batch, criterion, device, amp_dtype, metrics)
        scaler.scale(loss).backward()
        if max_grad_norm:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        if on_batch_end is not None and on_batch_end(step):
            break

    return metrics.compute()


def predictions_from_logits(logits):
    """Shared output conversion for OOF and inference."""
    return logits.float().softmax(dim=1)


@torch.inference_mode()
def valid_one_epoch(
    model,
    loader,
    criterion,
    device,
    *,
    amp_dtype=None,
    meter=ClassificationMetrics,
    return_predictions=False,
    sync_dist=True,
):
    """Return scores, optionally with local predictions and targets in loader order."""
    model.eval()
    device = torch.device(device)
    metrics = meter(device)
    # Rank-zero OOF uses the full dataset without any distributed collectives.
    if isinstance(model, DistributedDataParallel):
        model = model.module
    if sync_dist and dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)

    predictions, labels = [], []
    for batch in loader:
        _, logits, targets = _forward_batch(model, batch, criterion, device, amp_dtype, metrics)
        if return_predictions:
            predictions.append(predictions_from_logits(logits).cpu())
            labels.append(targets.cpu())

    scores = metrics.compute(sync_dist=sync_dist)
    if return_predictions:
        return scores, torch.cat(predictions), torch.cat(labels)
    return scores


@torch.inference_mode()
def predict_one_epoch(model, loader, device, *, amp_dtype=None):
    """Predict without requiring labels or a loss function."""
    model.eval()
    device = torch.device(device)
    outputs = []
    for batch in loader:
        inputs = batch if torch.is_tensor(batch) else batch[0]
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(inputs.to(device, non_blocking=True))
        outputs.append(predictions_from_logits(logits).cpu())
    return torch.cat(outputs)
