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
    metrics.update(loss, logits.argmax(dim=1), targets)
    return loss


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
):
    """Train once over loader. An optional hook may request an early stop."""
    model.train()
    device = torch.device(device)
    metrics = ClassificationMetrics(device)
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

    for step, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = _forward_batch(model, batch, criterion, device, amp_dtype, metrics)
        scaler.scale(loss).backward()
        if max_grad_norm:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        if on_batch_end is not None and on_batch_end(step):
            break

    return metrics.compute()


@torch.inference_mode()
def valid_one_epoch(model, loader, criterion, device, *, amp_dtype=None):
    """Evaluate one validation or test split without optimizer updates."""
    model.eval()
    device = torch.device(device)
    metrics = ClassificationMetrics(device)
    # Different ranks may have different batch counts. Sync buffers once, not per forward.
    if isinstance(model, DistributedDataParallel):
        model = model.module
    if dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)

    for batch in loader:
        _forward_batch(model, batch, criterion, device, amp_dtype, metrics)

    return metrics.compute()
