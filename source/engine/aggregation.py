"""Optional classification of volumes from slice probabilities."""

import torch

from .engine import predictions_from_logits
from .metrics import metric


def pool(probabilities, method, top_k, weights):
    p = torch.as_tensor(probabilities, dtype=torch.float64)
    if method == "mean":
        return p.mean(dim=0)
    if method == "weighted_mean":
        weights = p.new_tensor(weights)
        total = weights.sum()
        if weights.shape != (len(p),) or (weights < 0).any() or not total > 0:
            raise ValueError("Expected nonnegative weights with a positive sum")
        return (weights @ p) / total
    if method == "vote":
        return torch.bincount(p.argmax(dim=1), minlength=p.shape[1]).to(p.dtype) / len(p)
    if method not in ("topk_mean", "max"):
        raise ValueError(f"Unknown aggregation: {method}")
    k = 1 if method == "max" else top_k
    if type(k) is not int or k < 1:
        raise ValueError("top_k must be positive")
    # Binary ranking uses the positive class. Multiclass ranks each class separately.
    k = min(k, len(p))
    if p.shape[1] == 2:
        positive = p[:, 1].topk(k).values.mean()
        return torch.stack((1 - positive, positive))
    scores = p.topk(k, dim=0).values.mean(dim=0)
    return scores / scores.sum()


def aggregate(records, probabilities, method, top_k, *, labeled=True):
    probabilities = torch.as_tensor(probabilities, dtype=torch.float64)
    groups = {}
    for row, probs in zip(records, probabilities, strict=True):
        groups.setdefault(row["volume_id"], []).append((row, probs))
    result = {}
    for key, items in groups.items():
        rows, values = zip(*items, strict=True)
        if len({r.get("fold") for r in rows}) != 1:
            raise ValueError(f"Volume {key} crosses folds")
        target = ""
        if labeled:
            labels = {
                int(
                    r["volume_target"] if r.get("volume_target") not in (None, "") else r["target"]
                )
                for r in rows
            }
            if len(labels) != 1:
                raise ValueError(f"Inconsistent labels in {key}")
            target = labels.pop()
        weights = (
            [float(r["weight"] if r.get("weight") not in (None, "") else 1) for r in rows]
            if method == "weighted_mean"
            else None
        )
        probs = pool(torch.stack(values), method, top_k, weights)
        result[key] = {
            "fold": rows[0].get("fold", ""),
            "target": target,
            "probs": probs,
            "prediction": int(probs.argmax()),
            "num_slices": len(rows),
        }
    return result


def volume_scores(volumes, metrics):
    accuracy = metric(metrics)
    if accuracy is None:
        return {}
    probabilities = torch.stack([v["probs"] for v in volumes.values()]).float()
    targets = torch.tensor([v["target"] for v in volumes.values()])
    return {"acc": accuracy(probabilities, targets).item()}


def evaluate_volumes(records, probabilities, scores, method, top_k, metrics):
    volumes = aggregate(records, probabilities, method, top_k)
    volume_only = all(r.get("target") in (None, "") for r in records)
    if volume_only:
        scores = volume_scores(volumes, metrics)
    return scores, volumes, volume_only


def complete_batches(records, count, batch_size):
    """Extend a validation prefix until every selected volume is complete."""
    if count * batch_size >= len(records):
        return count
    last = {row["volume_id"]: i // batch_size + 1 for i, row in enumerate(records)}
    for index, row in enumerate(records):
        if index >= count * batch_size:
            break
        count = max(count, last[row["volume_id"]])
    return count


def validate_volumes(model, items, records, method, top_k, **batch):
    from source import engine

    scores, loss, logits, targets = engine.valid_one_epoch(model, items, **batch)
    probabilities = predictions_from_logits(logits)
    scores, _, _ = evaluate_volumes(
        records[: len(probabilities)], probabilities, scores, method, top_k, batch.get("metrics")
    )
    return scores, loss, logits, targets


def validation_plan(records, count, batch_size, method, top_k):
    from functools import partial

    validate = partial(validate_volumes, records=records, method=method, top_k=top_k)
    return validate, complete_batches(records, count, batch_size)
