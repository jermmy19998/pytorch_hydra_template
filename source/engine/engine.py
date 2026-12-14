"""Plain PyTorch training and evaluation loops. No Hydra, callbacks or experiment setup required."""

from contextlib import nullcontext

import torch
from more_itertools import peekable
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .metrics import ClassificationMetrics


def model_output(model, images):
    return model(images)


def forward_batch(model, batch, criterion, device):
    images, targets = (tensor.to(device, non_blocking=True) for tensor in batch)
    logits = model_output(model, images)
    return criterion(logits, targets), logits, targets


def predictions_from_logits(logits):
    return logits.float().softmax(dim=1)


def _combine(batches):
    return torch.cat(batches) if batches else torch.empty(0)


def validate_accumulation(accumulation):
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("accumulate_grad_batches must be a positive integer")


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
    meter=None,
    accumulate_grad_batches=1,
    check_finite=True,
    on_update=None,
):
    """Average sample losses over each update, including a short final window."""
    validate_accumulation(accumulate_grad_batches)
    model.train()
    device = torch.device(device)
    metrics = meter(device) if meter else ClassificationMetrics(device)
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    samples = 0
    batches = peekable(loader) if accumulate_grad_batches > 1 else loader
    for step, batch in enumerate(batches, 1):
        # Only peek within a window, never across an optimizer update or validation.
        update = step % accumulate_grad_batches == 0 or not batches
        size = len(batch[0])
        if not samples:
            optimizer.zero_grad(set_to_none=True)
            normalizer = size * accumulate_grad_batches
            finite = None
        samples += size
        defer = not update and isinstance(model, DistributedDataParallel)
        with model.no_sync() if defer else nullcontext():
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, outputs, targets = forward_batch(model, batch, criterion, device)
            metrics.update(loss, outputs, targets)
            del outputs, targets
            if check_finite:
                ok = torch.isfinite(loss.detach())
                finite = ok if finite is None else finite & ok
            if accumulate_grad_batches > 1:
                loss = loss * (size / normalizer)
            scaler.scale(loss).backward()
        if not update:
            continue
        # Correct short or uneven windows before AMP unscaling and clipping.
        if samples != normalizer:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(normalizer / samples)
        samples = 0
        if check_finite:
            if isinstance(model, DistributedDataParallel):
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite:
                raise FloatingPointError(f"Non-finite training loss at batch {step}")
        _optimizer_step(model, optimizer, scaler, max_grad_norm, check_finite, on_update)
        if on_batch_end is not None and on_batch_end(step):
            break
    return metrics.compute()


def _optimizer_step(model, optimizer, scaler, max_grad_norm, check_finite, on_update):
    """Clip unscaled gradients and advance EMA/scheduling only after real updates."""
    if max_grad_norm or check_finite:
        scaler.unscale_(optimizer)
        # AMP handles overflow by skipping the update and reducing its scale.
        if max_grad_norm:
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_grad_norm,
                error_if_nonfinite=check_finite and not scaler.is_enabled(),
            )
        elif not scaler.is_enabled():
            nn.utils.get_total_norm(
                [p.grad for p in model.parameters() if p.grad is not None],
                error_if_nonfinite=True,
            )
    scale = scaler.get_scale() if scaler.is_enabled() else None
    scaler.step(optimizer)
    scaler.update()
    if on_update and (scale is None or scaler.get_scale() >= scale):
        on_update()


@torch.inference_mode()
def valid_one_epoch(
    model,
    loader,
    criterion,
    device,
    *,
    amp_dtype=None,
    meter=None,
    return_predictions=False,
    sync_dist=True,
):
    """Return scores, optionally with local predictions and targets in loader order."""
    model.eval()
    device = torch.device(device)
    metrics = meter(device) if meter else ClassificationMetrics(device)
    # Rank-zero OOF uses the full dataset without any distributed collectives.
    if isinstance(model, DistributedDataParallel):
        model = model.module
    if sync_dist and dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)

    predictions, labels = [], []
    for batch in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, logits, targets = forward_batch(model, batch, criterion, device)
        metrics.update(loss, logits, targets)
        if return_predictions:
            predictions.append(predictions_from_logits(logits).cpu())
            labels.append(targets.cpu())

    scores = metrics.compute(sync_dist=sync_dist)
    if return_predictions:
        return scores, _combine(predictions), _combine(labels)
    return scores


@torch.inference_mode()
def predict_one_epoch(model, loader, device, *, amp_dtype=None):
    """Predict without requiring labels or a loss function."""
    model.eval()
    device = torch.device(device)
    outputs = []
    for batch in loader:
        images = batch if torch.is_tensor(batch) else batch[0]
        inputs = images.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model_output(model, inputs)
        outputs.append(predictions_from_logits(logits).cpu())
    return _combine(outputs)
