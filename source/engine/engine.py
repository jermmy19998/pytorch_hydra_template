"""Plain PyTorch training and evaluation loops. No Hydra, callbacks or experiment setup required."""

from contextlib import nullcontext
from math import isfinite
from pathlib import Path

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


def _epoch_result(loss_mean, accuracy, batches):
    if not batches:
        raise ValueError("No samples in epoch")
    scores = {"acc": accuracy.compute().item()} if accuracy is not None else {}
    logits, targets = concatenate(batches)
    return scores, loss_mean.compute().item(), logits, targets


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
    """Return scores, mean loss, and local CPU logits and targets in training order."""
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
    batches = []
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
                loss, logits, targets = forward_batch(model, batch, criterion, device)
            loss_mean.update(loss.detach().float().expand(size))
            if accuracy is not None:
                accuracy.update(logits.detach(), targets)
            batches.append((logits.detach().cpu(), targets.detach().cpu()))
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
    return _epoch_result(loss_mean, accuracy, batches)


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
):
    """Return scores, mean loss, and local CPU logits and targets in validation order."""
    model.eval()
    device = torch.device(device)
    loss_mean = MeanMetric(sync_on_compute=False, nan_strategy="disable").to(device)
    accuracy = send_to_device(metric(metrics), device)
    batches = []
    for batch in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, logits, targets = forward_batch(model, batch, criterion, device)
        loss_mean.update(loss.float().expand(find_batch_size(batch)))
        if accuracy is not None:
            accuracy.update(logits, targets)
        batches.append((logits.detach().cpu(), targets.detach().cpu()))
    return _epoch_result(loss_mean, accuracy, batches)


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


def evaluate_oof(config, jobs, results, rows, device):
    """Run each selected best checkpoint on its full held-out split after training."""
    from grayai.inference import OOF

    from source import engine
    from source.dataset.dataloader import build_loader
    from source.dataset.dataset import dataset_constructor
    from source.dataset.io import check_prediction, oof_fold_numbers
    from source.dataset.transforms import valid_transform
    from source.models.model import build_model
    from source.utils.logging import log_oof, report_cv
    from source.utils.runtime import amp_dtype_for

    from .checkpoint import prediction_weights
    from .loss import build_loss

    root = Path(config.paths.output_dir)
    numbers = oof_fold_numbers(rows)
    oof = OOF(summary=True)
    volume_oof = OOF() if config.aggregation != "none" else None
    single = len(jobs) == 1
    if single:
        model = results[jobs[0].training.fold]["model"]
    else:
        model = build_model(config.model, restore=True).to(device)
        dataset = dataset_constructor(config.data, rows)
    criterion = build_loss(config.loss, device)
    dtype = amp_dtype_for(device, config.trainer.precision)
    table = []

    def add_fold(collector, path, fold, probs, targets, ids):
        collector.update(numbers[fold], probs, targets, ids)
        if single:
            collector.save(path)
        else:
            part = OOF()
            part.update(numbers[fold], probs, targets, ids)
            part.save(path)

    for job in jobs:
        fold = job.training.fold
        result = results[fold]
        best = result["best_model_path"]
        if not best:
            raise ValueError(f"No best checkpoint for fold {fold}. Check the validation schedule.")
        held = {key: row for key, row in rows.items() if row["fold"] == fold}
        valid = (
            result["split"].valid
            if single
            else dataset(held, transform=valid_transform(job.data.transforms))
        )
        loader = build_loader(valid, job.data)
        with prediction_weights(model, best, restore=single):
            scores, loss, logits, targets = engine.valid_one_epoch(
                model, loader, criterion, device, metrics=job.metric, amp_dtype=dtype
            )
        probs = predictions_from_logits(logits)
        if not torch.isfinite(probs).all():
            raise ValueError(f"Non-finite predictions for fold {fold}")
        for key, label in zip(held, targets.tolist(), strict=True):
            check_prediction(key, held[key], {"fold": fold, "target": label})

        folder = Path(job.paths.output_dir)
        if volume_oof is not None:
            from .aggregation import evaluate_volumes

            scores, groups, volume_only = evaluate_volumes(
                list(held.values()), probs, scores, config.aggregation, config.top_k, config.metric
            )
            group_probs = torch.stack([row["probs"] for row in groups.values()])
            labels = torch.tensor([row["target"] for row in groups.values()])
            add_fold(
                volume_oof, folder / "oof_volume.csv", fold, group_probs, labels, list(groups)
            )
            if volume_only:
                targets = None

        add_fold(oof, folder / "oof.csv", fold, probs, targets, list(held))
        scores = {"loss": loss, **scores}
        log_oof(job, result, scores)
        table.append(
            {
                "fold": fold,
                "samples": len(held),
                "checkpoint": best,
                **{f"oof/{key}": float(value) for key, value in scores.items()},
            }
        )

    merged = oof.compute()
    oof.save(root / "oof.csv")
    volume_count = 0
    if volume_oof is not None:
        volume_oof.save(root / "oof_volume.csv")
        grouped = volume_oof.compute()
        volume_count = len(grouped.ids)
        if merged.targets is None:
            merged = grouped
    accuracy = metric(config.metric)
    scores = {"acc": accuracy(merged.preds, merged.targets).item()} if accuracy is not None else {}
    return report_cv(config, table, scores, len(rows), volume_count)
