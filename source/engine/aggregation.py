"""Optional classification of volumes from slice probabilities."""

import numpy as np


def pool(probabilities, method, top_k, weights):
    p = np.asarray(probabilities, dtype=float)
    if method == "mean":
        return p.mean(axis=0)
    if method == "weighted_mean":
        if min(weights) < 0 or not sum(weights):
            raise ValueError("Expected nonnegative weights with a positive sum")
        return np.average(p, axis=0, weights=weights)
    if method == "vote":
        return np.bincount(p.argmax(axis=1), minlength=p.shape[1]) / len(p)
    if method not in ("topk_mean", "max"):
        raise ValueError(f"Unknown aggregation: {method}")
    k = 1 if method == "max" else top_k
    if type(k) is not int or k < 1:
        raise ValueError("top_k must be positive")
    # Binary ranking uses the positive class. Multiclass ranks each class separately.
    scores = np.sort(p, axis=0)[-k:].mean(axis=0)
    if p.shape[1] == 2:
        return np.array([1 - scores[1], scores[1]])
    return scores / scores.sum()


def aggregate(records, probabilities, method, top_k, *, labeled=True):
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
        probs = pool(values, method, top_k, weights)
        result[key] = {
            "fold": rows[0].get("fold", ""),
            "target": target,
            "probs": probs,
            "prediction": int(probs.argmax()),
            "num_slices": len(rows),
        }
    return result


def volume_metrics(volumes):
    import torch
    from torchmetrics.functional.classification import binary_auroc, multiclass_accuracy

    labels = torch.tensor([v["target"] for v in volumes.values()])
    p = torch.tensor(np.stack([v["probs"] for v in volumes.values()]))
    scores = {
        "volume_acc": multiclass_accuracy(
            p, labels, num_classes=p.shape[1], average="micro"
        ).item(),
        "volume_loss": torch.nn.functional.nll_loss(p.clamp_min(1e-15).log(), labels).item(),
    }
    if p.shape[1] == 2 and labels.unique().numel() == 2:
        scores["volume_auc"] = binary_auroc(p[:, 1], labels).item()
    return scores


def evaluate_volumes(records, probabilities, scores, method, top_k, objective):
    """Keep the optimization loss but omit slice metrics for volume-only labels."""
    volumes = aggregate(records, probabilities.tolist(), method, top_k)
    volume_only = all(r.get("target") in (None, "") for r in records)
    if volume_only:
        scores = {key: value for key, value in scores.items() if key == objective}
    return {**scores, **volume_metrics(volumes)}, volumes, volume_only


def validate_volumes(model, items, records, method, top_k, objective, **batch):
    from source import engine

    scores, probabilities, _ = engine.valid_one_epoch(
        model, items, return_predictions=True, **batch
    )
    scores, _, _ = evaluate_volumes(
        records[: len(probabilities)], probabilities, scores, method, top_k, objective
    )
    return scores
