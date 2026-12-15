"""Plain PyTorch training and evaluation loops. No Hydra, callbacks or experiment setup required."""

from contextlib import nullcontext

import torch
from torch import nn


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


def _updates(loader, accumulation):
    """Look ahead only inside a window so a short tail still triggers an optimizer update."""
    batches = iter(loader)
    for batch in batches:
        for _ in range(accumulation - 1):
            following = next(batches, None)
            if following is None:
                break
            yield batch, False
            batch = following
        yield batch, True


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    *,
    accelerator=None,
    scaler=None,
    amp_dtype=None,
    max_grad_norm=None,
    on_batch_end=None,
    metrics=None,
    accumulate_grad_batches=1,
    check_finite=True,
    on_update=None,
):
    """Average sample losses over each update, including a short final window."""
    from .metrics import compute_scores, epoch_metrics

    validate_accumulation(accumulate_grad_batches)
    model.train()
    device = torch.device(device)
    loss_mean, scores = epoch_metrics(device, metrics, distributed=accelerator is not None)
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    samples = 0
    for step, (batch, update) in enumerate(_updates(loader, accumulate_grad_batches), 1):
        size = len(batch[0])
        if not samples:
            optimizer.zero_grad(set_to_none=True)
            normalizer = size * accumulate_grad_batches
            finite = None
        samples += size
        with accelerator.no_sync(model) if accelerator and not update else nullcontext():
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, outputs, targets = forward_batch(model, batch, criterion, device)
            loss_mean.update(loss.detach().float().expand(size))
            scores.update(outputs.detach(), targets)
            del outputs, targets
            if check_finite:
                ok = torch.isfinite(loss.detach())
                finite = ok if finite is None else finite & ok
            if accumulate_grad_batches > 1:
                loss = loss * (size / normalizer)
            scaled_loss = scaler.scale(loss)
            if accelerator:
                accelerator.backward(scaled_loss)
            else:
                scaled_loss.backward()
        if not update:
            continue
        # Correct short or uneven windows before AMP unscaling and clipping.
        if samples != normalizer:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(normalizer / samples)
        samples = 0
        if check_finite and accelerator:
            finite = accelerator.reduce(finite.int(), reduction="sum") == accelerator.num_processes
        if check_finite and not finite:
            raise FloatingPointError(f"Non-finite training loss at batch {step}")
        _optimizer_step(model, optimizer, scaler, max_grad_norm, check_finite, on_update)
        if on_batch_end is not None and on_batch_end(step):
            break
    return compute_scores(loss_mean, scores)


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
    metrics=None,
    return_predictions=False,
):
    """Return scores, optionally with local predictions and targets in loader order."""
    from .metrics import compute_scores, epoch_metrics

    model.eval()
    device = torch.device(device)
    loss_mean, scores = epoch_metrics(device, metrics)
    predictions, labels = [], []
    for batch in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, logits, targets = forward_batch(model, batch, criterion, device)
        loss_mean.update(loss.float().expand(len(targets)))
        scores.update(logits, targets)
        if return_predictions:
            predictions.append(predictions_from_logits(logits).cpu())
            labels.append(targets.cpu())

    scores = compute_scores(loss_mean, scores)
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
