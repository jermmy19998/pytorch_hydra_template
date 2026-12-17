"""Plain PyTorch training and evaluation loops. No Hydra, callbacks or experiment setup required."""

from contextlib import nullcontext
from math import isfinite

import torch
from accelerate.utils import concatenate, find_batch_size, send_to_device
from torch import nn
from torchmetrics import MeanMetric

from .metrics import metric


def model_output(model, images):
    """Select the classification logits here for training, validation and inference."""
    output = model(images)
    if isinstance(output, dict):
        return output["logits"]
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def forward_batch(model, batch, criterion, device):
    images, targets = send_to_device(batch, device, non_blocking=True)
    logits = model_output(model, images)
    return criterion(logits, targets), logits, targets


def predictions_from_logits(logits):
    return logits.float().softmax(dim=1)


def _combine(batches):
    return concatenate(batches) if batches else torch.empty(0)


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
    amp_dtype=None,
    max_grad_norm=None,
    on_batch_end=None,
    metrics=None,
    accumulate_grad_batches=1,
    check_finite=True,
    on_update=None,
):
    """Average sample losses over each update, including a short final window."""
    if accelerator is not None:
        accumulate_grad_batches = accelerator.gradient_accumulation_steps
    validate_accumulation(accumulate_grad_batches)
    if max_grad_norm is not None and (
        type(max_grad_norm) not in (int, float)
        or not isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError("trainer.gradient_clip_val must be finite and positive or null")
    model.train()
    device = torch.device(device)
    distributed = accelerator is not None and accelerator.use_distributed
    loss_mean = MeanMetric(sync_on_compute=distributed, nan_strategy="disable").to(device)
    accuracy = send_to_device(metric(metrics, distributed=distributed), device)
    backward = accelerator.backward if accelerator else torch.autograd.backward
    # Accelerate divides the loss in backward. A batch limit can end before the loader does.
    divisor = accelerator.gradient_accumulation_steps if accelerator else 1
    samples = 0
    for step, (batch, update) in enumerate(_updates(loader, accumulate_grad_batches), 1):
        size = find_batch_size(batch)
        if not samples:
            optimizer.zero_grad(set_to_none=True)
            normalizer = size * accumulate_grad_batches
            finite = None
        samples += size
        # A batch limit can cut a window short before Accelerate sees the loader end.
        if accelerator and update and step % accumulate_grad_batches:
            accelerator.step = accumulate_grad_batches - 1
        with accelerator.accumulate(model) if accelerator else nullcontext():
            if accelerator:
                update = accelerator.sync_gradients
            with (
                accelerator.autocast()
                if accelerator
                else torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None)
            ):
                loss, outputs, targets = forward_batch(model, batch, criterion, device)
            loss_mean.update(loss.detach().float().expand(size))
            if accuracy is not None:
                accuracy.update(outputs.detach(), targets)
            del outputs, targets
            if check_finite:
                ok = torch.isfinite(loss.detach())
                finite = ok if finite is None else finite & ok
            if size * divisor != normalizer:
                loss = loss * (size * divisor / normalizer)
            backward(loss)
        if not update:
            continue
        if check_finite and distributed:
            finite = accelerator.reduce(finite.int(), reduction="sum") == accelerator.num_processes
        if check_finite and not finite:
            raise FloatingPointError(f"Non-finite training loss at batch {step}")
        _optimizer_step(
            model,
            optimizer,
            accelerator,
            max_grad_norm,
            check_finite,
            on_update,
            correction=normalizer / samples,
        )
        samples = 0
        if on_batch_end is not None and on_batch_end(step):
            break
    if not loss_mean.update_called:
        raise ValueError("No samples in epoch")
    scores = {"loss": loss_mean.compute().item()}
    if accuracy is not None:
        scores["acc"] = accuracy.compute().item()
    return scores


def _optimizer_step(
    model, optimizer, accelerator, max_grad_norm, check_finite, on_update, *, correction
):
    """Clip unscaled gradients and advance EMA/scheduling only after real updates."""
    if correction != 1:
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(correction)
    check_grad = check_finite and (accelerator is None or accelerator.scaler is None)
    if max_grad_norm:
        clip = accelerator.clip_grad_norm_ if accelerator else nn.utils.clip_grad_norm_
        norm = clip(model.parameters(), max_grad_norm)
        if check_grad and not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient norm")
    elif check_grad:
        nn.utils.get_total_norm(
            [p.grad for p in model.parameters() if p.grad is not None], error_if_nonfinite=True
        )
    optimizer.step()
    if on_update and not (accelerator and accelerator.optimizer_step_was_skipped):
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
    model.eval()
    device = torch.device(device)
    loss_mean = MeanMetric(sync_on_compute=False, nan_strategy="disable").to(device)
    accuracy = send_to_device(metric(metrics), device)
    predictions, labels = [], []
    for batch in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, logits, targets = forward_batch(model, batch, criterion, device)
        loss_mean.update(loss.float().expand(find_batch_size(batch)))
        if accuracy is not None:
            accuracy.update(logits, targets)
        if return_predictions:
            predictions.append(send_to_device(predictions_from_logits(logits), "cpu"))
            labels.append(send_to_device(targets, "cpu"))

    if not loss_mean.update_called:
        raise ValueError("No samples in epoch")
    scores = {"loss": loss_mean.compute().item()}
    if accuracy is not None:
        scores["acc"] = accuracy.compute().item()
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
        inputs = send_to_device(images, device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model_output(model, inputs)
        outputs.append(send_to_device(predictions_from_logits(logits), "cpu"))
    return _combine(outputs)
