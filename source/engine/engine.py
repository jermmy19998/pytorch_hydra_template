"""Plain PyTorch training and evaluation loops. No Hydra, callbacks or experiment setup required."""

from contextlib import nullcontext

import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .metrics import ClassificationMetrics, RegressionMetrics


def _forward_batch(model, batch, criterion, device, amp_dtype, metrics, task):
    """Keep preprocessing, loss and metric computation identical across splits."""
    images, targets = batch
    images = images.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model(images)
        if task == "regression":
            logits = predictions_from_logits(logits, task)
            targets = targets.float().reshape(-1)
            if logits.shape != targets.shape:
                raise ValueError("Expected one regression target per sample")
        loss = criterion(logits, targets)
    metrics.update(loss, logits, targets)
    return loss, logits, targets


def _microbatches(loader, accumulation):
    """Keep at most one pending batch, even for unsized iterators and large windows."""
    if accumulation == 1:
        for batch in loader:
            yield batch, True
        return
    iterator = iter(loader)
    batch = next(iterator, None)
    while batch is not None:
        for i in range(accumulation):
            if i + 1 == accumulation:
                yield batch, True
                batch = next(iterator, None)
                break
            following = next(iterator, None)
            yield batch, following is None
            batch = following
            if batch is None:
                return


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
    task="classification",
    accumulate_grad_batches=1,
    check_finite=True,
    on_update=None,
):
    """Average sample losses over each update, including a short final window."""
    if type(accumulate_grad_batches) is not int or accumulate_grad_batches < 1:
        raise ValueError("accumulate_grad_batches must be a positive integer")
    model.train()
    device = torch.device(device)
    metrics = (meter or (RegressionMetrics if task == "regression" else ClassificationMetrics))(
        device
    )
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    samples = 0
    for step, (batch, update) in enumerate(_microbatches(loader, accumulate_grad_batches), 1):
        size = len(batch[0])
        if not samples:
            optimizer.zero_grad(set_to_none=True)
            normalizer = size * accumulate_grad_batches
            finite = None
        samples += size
        defer = not update and isinstance(model, DistributedDataParallel)
        with model.no_sync() if defer else nullcontext():
            loss, _, _ = _forward_batch(model, batch, criterion, device, amp_dtype, metrics, task)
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
        if on_batch_end is not None and on_batch_end(step):
            break
    return metrics.compute()


def predictions_from_logits(logits, task="classification"):
    """Shared output conversion for validation, OOF and inference."""
    if task == "regression":
        if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
            return logits.float().reshape(-1)
        raise ValueError("Regression requires a scalar output per sample")
    if task != "classification":
        raise ValueError("Expected classification or regression")
    return logits.float().softmax(dim=1)


@torch.inference_mode()
def valid_one_epoch(
    model,
    loader,
    criterion,
    device,
    *,
    amp_dtype=None,
    meter=None,
    task="classification",
    return_predictions=False,
    sync_dist=True,
):
    """Return scores, optionally with local predictions and targets in loader order."""
    model.eval()
    device = torch.device(device)
    metrics = (meter or (RegressionMetrics if task == "regression" else ClassificationMetrics))(
        device
    )
    # Rank-zero OOF uses the full dataset without any distributed collectives.
    if isinstance(model, DistributedDataParallel):
        model = model.module
    if sync_dist and dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)

    predictions, labels = [], []
    for batch in loader:
        _, logits, targets = _forward_batch(
            model, batch, criterion, device, amp_dtype, metrics, task
        )
        if return_predictions:
            predictions.append(predictions_from_logits(logits, task).cpu())
            labels.append(targets.cpu())

    scores = metrics.compute(sync_dist=sync_dist)
    if return_predictions:
        if not predictions:
            return scores, torch.empty(0), torch.empty(0)
        return scores, torch.cat(predictions), torch.cat(labels)
    return scores


@torch.inference_mode()
def predict_one_epoch(model, loader, device, *, amp_dtype=None, task="classification"):
    """Predict without requiring labels or a loss function."""
    model.eval()
    device = torch.device(device)
    outputs = []
    for batch in loader:
        inputs = batch if torch.is_tensor(batch) else batch[0]
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(inputs.to(device, non_blocking=True))
        outputs.append(predictions_from_logits(logits, task).cpu())
    return torch.cat(outputs)
