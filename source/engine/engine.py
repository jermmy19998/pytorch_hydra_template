"""Plain PyTorch training and evaluation loops. No Hydra, callbacks or experiment setup required."""

from contextlib import nullcontext

import torch
from more_itertools import flatten, peekable
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from . import classification_engine, detection_engine, regression_engine, segmentation_engine
from .metrics import loss_meter

ENGINES = {
    "classification": classification_engine,
    "regression": regression_engine,
    "segmentation": segmentation_engine,
    "detection": detection_engine,
}


def _forward(engine, model, batch, criterion, device):
    images, targets = batch
    images = _inputs(images, device)
    targets = (
        targets.to(device, non_blocking=True)
        if torch.is_tensor(targets)
        else _boxes_to(targets, device)
    )
    return engine.forward_batch(model, images, targets, criterion)


def _boxes_to(items, device):
    return [
        {k: v.to(device, non_blocking=device != "cpu") for k, v in item.items()} for item in items
    ]


def _inputs(images, device):
    if not torch.is_tensor(images):
        return [x.to(device, non_blocking=True) for x in images]
    return images.to(device, non_blocking=True)


def _cpu(values):
    return values.cpu() if torch.is_tensor(values) else _boxes_to(values, "cpu")


def _combine(batches):
    if not batches:
        return torch.empty(0)
    return torch.cat(batches) if torch.is_tensor(batches[0]) else list(flatten(batches))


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
    engine = ENGINES[task]
    metrics = meter(device) if meter else loss_meter(device, task)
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
                loss, outputs, targets = _forward(engine, model, batch, criterion, device)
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
    task="classification",
    return_predictions=False,
    on_outputs=None,
    sync_dist=True,
):
    """Return scores, optionally with local predictions and targets in loader order."""
    model.eval()
    device = torch.device(device)
    engine = ENGINES[task]
    metrics = meter(device) if meter else loss_meter(device, task)
    # Rank-zero OOF uses the full dataset without any distributed collectives.
    if isinstance(model, DistributedDataParallel):
        model = model.module
    if sync_dist and dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)

    predictions, labels = [], []
    for batch in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, logits, targets = _forward(engine, model, batch, criterion, device)
        metrics.update(loss, logits, targets)
        if on_outputs is not None:
            on_outputs(logits)
        if return_predictions:
            predictions.append(_cpu(engine.predictions_from_logits(logits)))
            labels.append(_cpu(targets))

    scores = metrics.compute(sync_dist=sync_dist)
    if return_predictions:
        return scores, _combine(predictions), _combine(labels)
    return scores


@torch.inference_mode()
def predict_one_epoch(model, loader, device, *, amp_dtype=None, task="classification"):
    """Predict without requiring labels or a loss function."""
    model.eval()
    device = torch.device(device)
    engine = ENGINES[task]
    outputs = []
    for batch in loader:
        images = batch if task == "detection" or torch.is_tensor(batch) else batch[0]
        inputs = _inputs(images, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = engine.model_output(model, inputs)
        outputs.append(_cpu(engine.predictions_from_logits(logits)))
    return _combine(outputs)
