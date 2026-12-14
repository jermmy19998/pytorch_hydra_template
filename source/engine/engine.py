"""Plain PyTorch training and evaluation loops. No Hydra, callbacks or experiment setup required."""

from contextlib import nullcontext

import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .tasks import TASKS


def _forward_batch(model, batch, criterion, device, amp_dtype, metrics, adapter):
    images, targets = adapter.prepare(batch, device)
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        loss, outputs = adapter.step(model, images, targets, criterion)
    metrics.update(loss, outputs, targets)
    return loss, outputs, targets


def _microbatches(loader, accumulation):
    """Keep at most one pending batch, even for unsized iterators and large windows."""
    if accumulation == 1:
        for batch in loader:
            yield batch, True
        return
    iterator = iter(loader)
    batch = next(iterator, None)
    step = 0
    while batch is not None:
        step += 1
        if step % accumulation == 0:
            # Do not advance the loader before an optimizer update or validation.
            yield batch, True
            batch = next(iterator, None)
        else:
            following = next(iterator, None)
            yield batch, following is None
            batch = following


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
    task="classification",
    accumulate_grad_batches=1,
    check_finite=True,
    on_update=None,
):
    """Average sample losses over each update, including a short final window."""
    validate_accumulation(accumulate_grad_batches)
    model.train()
    device = torch.device(device)
    adapter = TASKS[task]
    metrics = (meter or adapter.meter)(device)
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
            loss, _, _ = _forward_batch(
                model, batch, criterion, device, amp_dtype, metrics, adapter
            )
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


def predictions_from_logits(logits, task="classification"):
    """Shared output conversion for validation, OOF and inference."""
    return TASKS[task].predict(logits)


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
    on_outputs=None,
    sync_dist=True,
):
    """Return scores, optionally with local predictions and targets in loader order."""
    model.eval()
    device = torch.device(device)
    adapter = TASKS[task]
    metrics = (meter or adapter.meter)(device)
    # Rank-zero OOF uses the full dataset without any distributed collectives.
    if isinstance(model, DistributedDataParallel):
        model = model.module
    if sync_dist and dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)

    predictions, labels = [], []
    for batch in loader:
        _, logits, targets = _forward_batch(
            model, batch, criterion, device, amp_dtype, metrics, adapter
        )
        if on_outputs is not None:
            on_outputs(logits)
        if return_predictions:
            predictions.append(adapter.cpu(adapter.predict(logits)))
            labels.append(adapter.cpu(targets))

    scores = metrics.compute(sync_dist=sync_dist)
    if return_predictions:
        if not predictions:
            return scores, torch.empty(0), torch.empty(0)
        return scores, adapter.combine(predictions), adapter.combine(labels)
    return scores


@torch.inference_mode()
def predict_one_epoch(model, loader, device, *, amp_dtype=None, task="classification"):
    """Predict without requiring labels or a loss function."""
    model.eval()
    device = torch.device(device)
    adapter = TASKS[task]
    outputs = []
    for batch in loader:
        inputs = adapter.inputs(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = adapter.forward(model, inputs)
        outputs.append(adapter.cpu(adapter.predict(logits)))
    return adapter.combine(outputs)
