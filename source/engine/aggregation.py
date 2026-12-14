"""One definition of volume probabilities for validation, OOF, inference and review."""

from collections import defaultdict

import numpy as np
from more_itertools import roundrobin

from source.folds import identifier


def pool(values, method, k, weights=None):
    p = np.asarray(values, dtype=np.float64)
    if (
        p.ndim != 2
        or p.shape[1] < 2
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.allclose(p.sum(1), 1, atol=1e-4)
    ):
        raise ValueError("Aggregation requires classification probabilities")
    if method == "mean":
        return p.mean(0)
    if method == "weighted_mean":
        w = np.array(weights, dtype=float)
        if w.shape != (len(p),) or not np.isfinite(w).all() or np.any(w < 0) or not w.sum():
            raise ValueError(
                "Provide finite nonnegative weight values with positive sum per volume"
            )
        return np.average(p, axis=0, weights=w)
    if method == "vote":
        return np.bincount(p.argmax(1), minlength=p.shape[1]) / len(p)
    if method not in ("max", "topk_mean") or type(k) != int or k < 1:
        raise ValueError("Use mean, max, topk_mean, weighted_mean or vote and positive top_k")
    n = 1 if method == "max" else k
    best = np.sort(p, axis=0)[-n:].mean(0)
    if len(best) == 2:
        return np.array([1 - best[1], best[1]])
    return best / best.sum()


def aggregate(records, probabilities, method, k=5, *, labeled=True):
    groups = defaultdict(list)
    for row, values in zip(records, probabilities, strict=True):
        key = identifier(row.get("volume_id"))
        groups[key].append((row, values))
    output = {}
    for key, items in groups.items():
        rows, probs = zip(*items, strict=True)
        folds = {r.get("fold") for r in rows}
        slices = [int(r["slice_id"]) for r in rows if str(r.get("slice_id", "")) != ""]
        if len(folds) != 1 or (len(rows) > 1 and len(set(slices)) != len(rows)):
            raise ValueError(f"Cross-fold or missing/duplicate slice in volume {key}")
        p = pool(probs, method, k, [r.get("weight") for r in rows])
        y = None
        if labeled:
            targets = {
                int(r["volume_target"]) for r in rows if str(r.get("volume_target", "")) != ""
            }
            if (
                len(targets) != 1
                or not 0 <= next(iter(targets)) < len(p)
                or any(str(r.get("volume_target", "")) == "" for r in rows)
            ):
                raise ValueError(f"Expected one consistent volume_target for {key}")
            y = targets.pop()
        output[key] = {
            "fold": folds.pop(),
            "target": y,
            "probs": p.tolist(),
            "prediction": int(p.argmax()),
            "num_slices": len(rows),
        }
    return output


def volume_metrics(volumes):
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    rows = list(volumes.values())
    y = np.array([r["target"] for r in rows])
    p = np.array([r["probs"] for r in rows])
    scores = {
        "volume_acc": float(accuracy_score(y, p.argmax(1))),
        "volume_loss": float(log_loss(y, p.clip(1e-15, 1), labels=np.arange(p.shape[1]))),
    }
    if p.shape[1] == 2 and len(set(y)) == 2:
        scores["volume_auc"] = float(roc_auc_score(y, p[:, 1]))
    return scores


def validation_volumes(rows, predictions, method, k, *, distributed=False):
    import torch.distributed as dist

    values = predictions.tolist()
    if distributed and dist.is_initialized():
        shards = [None] * dist.get_world_size()
        dist.all_gather_object(shards, values)
        values = list(roundrobin(*shards))
    if len(values) != len(rows):
        raise ValueError("Volume evaluation requires the complete validation fold in sample order")
    return aggregate(rows, values, method, k)


def validate_labels(cfg, data):
    """Check supervision before training and return whether only volume labels exist."""
    volume_monitor = cfg.metric.monitor.startswith("val/volume_")
    if cfg.aggregation == "none":
        if volume_monitor:
            raise ValueError("Volume metrics require aggregation, e.g. aggregation=mean")
        if (
            cfg.task in ("classification", "regression")
            and data.external
            and any(
                str(row.get("volume_target", "")) and not str(row.get("target", ""))
                for row in data.rows.values()
            )
        ):
            raise ValueError(
                "Missing target; use aggregation and volume_target for weak supervision"
            )
        return False

    if (
        cfg.task != "classification"
        or not data.valid.records
        or cfg.trainer.get("overfit_batches")
    ):
        raise ValueError(
            "Volume aggregation requires a complete classification CSV validation fold"
        )
    labels = {bool(str(row.get("target", ""))) for row in data.rows.values()}
    if len(labels) > 1:
        raise ValueError("Provide target for every slice or leave all slice labels blank")
    weak = not labels.pop()
    if weak and not volume_monitor:
        raise ValueError("Volume-only labels require a volume monitor")
    return weak
