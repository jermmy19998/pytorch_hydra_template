"""CSV-aligned out-of-fold predictions for classification."""

import csv
import json
import logging
import os
from collections import Counter
from pathlib import Path
from statistics import fmean, pstdev

import torch

from source import engine
from source.dataset.io import (
    check_prediction,
    fold_id,
    identifier,
    read_rows,
    sort_key,
    write_predictions,
    write_table,
    write_volumes,
)
from source.engine.checkpoint import prediction_weights
from source.engine.metrics import metric


def generate_oof(
    model,
    loader,
    records,
    *,
    fold,
    output_dir,
    weights=None,
    restore=True,
    aggregation="none",
    top_k=5,
    **batch,
):
    """Predict every held-out sample in manifest order, independently of epoch limits."""
    with prediction_weights(model, weights, restore=restore):
        scores, probabilities, targets = engine.valid_one_epoch(
            model, loader, return_predictions=True, **batch
        )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if aggregation != "none":
        from source.engine.aggregation import evaluate_volumes

        scores, volumes, volume_only = evaluate_volumes(
            records, probabilities, scores, aggregation, top_k, batch.get("metrics")
        )
        if volume_only:
            targets = [""] * len(records)
        write_volumes(root / "oof_volume.csv", volumes)
    path = root / "oof.csv"
    ids = [row["sample_id"] for row in records]
    write_predictions(path, ids, probabilities, fold=fold, targets=targets)
    return scores, str(path)


def _read_fold(path, fold, manifest, rows, columns):
    selected = []
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"sample_id", "fold", "target", "prediction", "prob_0"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Expected classification OOF columns")
        if columns is not None and reader.fieldnames != columns:
            raise ValueError("Inconsistent OOF columns")
        for row in reader:
            index = identifier(row["sample_id"])
            if index in rows or fold_id(row["fold"]) != fold:
                raise ValueError(f"Invalid or duplicate OOF sample {index} in fold {fold}")
            check_prediction(index, manifest.get(index), row)
            rows[index] = row
            selected.append(row)
        return reader.fieldnames, selected


def _pooled_scores(rows, columns, metrics, volumes=None):
    if volumes and all(row["target"] == "" for row in rows):
        from .aggregation import volume_scores

        return volume_scores(volumes, metrics)
    accuracy = metric(metrics)
    if accuracy is None:
        return {}
    keys = [key for key in columns if key.startswith("prob_")]
    probabilities = torch.tensor([[float(row[key]) for key in keys] for row in rows])
    targets = torch.tensor([int(row["target"]) for row in rows])
    return {"acc": accuracy(probabilities, targets).item()}


def merge_oof(
    files,
    output_dir,
    *,
    checkpoints=None,
    fold_metrics=None,
    metrics=None,
    monitor=None,
    manifest=None,
    aggregation="none",
    top_k=5,
):
    """Merge only the requested folds, never stale files from a previous job."""
    if not files:
        raise ValueError("No OOF files selected")
    if manifest is None:
        manifest = read_rows(Path(output_dir) / "fold.csv")
    if monitor is None:
        monitor = (metrics or {}).get("monitor", "val/acc")
    counts = Counter(r["fold"] for r in manifest.values())
    rows = {}
    columns = None
    scores = []
    for fold, path in files.items():
        columns, selected = _read_fold(path, fold, manifest, rows, columns)
        count = len(selected)
        expected = counts[fold]
        if not count or count != expected:
            raise ValueError(f"Incomplete OOF fold {fold}: expected {expected}, got {count}")
        checkpoint = (checkpoints or {}).get(fold)
        if fold_metrics is None:
            if any(row["target"] == "" for row in selected):
                raise ValueError("Volume-only OOF requires volume metrics, not slice accuracy")
            values = _pooled_scores(selected, columns, metrics)
        else:
            values = {
                k.removeprefix("oof/"): float(v)
                for k, v in fold_metrics[fold].items()
                if k.startswith("oof/")
            }
        key = monitor.removeprefix("val/")
        if key not in values:
            raise ValueError(f"Missing OOF metric {key!r} in fold {fold}")
        result = {
            "fold": fold,
            "samples": count,
            "score": values[key],
            "checkpoint": os.path.relpath(checkpoint, output_dir) if checkpoint else "",
        }
        result.update({f"oof/{k}": v for k, v in values.items()})
        if "acc" in values:
            result["accuracy"] = values["acc"]
        scores.append(result)
    root = Path(output_dir)
    ordered = sorted(rows, key=sort_key)
    write_table(root / "oof.csv", (rows[i] for i in ordered), columns)
    extra = {}
    volumes = None
    if aggregation != "none":
        from source.engine.aggregation import aggregate

        probs = [key for key in columns if key.startswith("prob_")]
        volumes = aggregate(
            [manifest[i] for i in ordered],
            [[float(rows[i][key]) for key in probs] for i in ordered],
            aggregation,
            top_k,
        )
        write_volumes(root / "oof_volume.csv", volumes)
        extra["volumes"] = len(volumes)
    pooled = _pooled_scores(rows.values(), columns, metrics, volumes)
    extra["oof_metrics"] = pooled
    if "acc" in pooled:
        extra["oof_accuracy"] = pooled["acc"]
    return summarize_folds(scores, len(manifest), root, monitor, **extra)


def summarize_folds(scores, pool_size, root, monitor, **extra):
    values = [score["score"] for score in scores]
    summary = {
        "folds": [score["fold"] for score in scores],
        "samples": sum(score["samples"] for score in scores),
        "pool_size": pool_size,
        **extra,
        "monitor": monitor,
        "mean_score": fmean(values),
        "std_score": pstdev(values),
    }
    summary["complete"] = summary["samples"] == pool_size
    if all("accuracy" in row for row in scores):
        accuracies = [score["accuracy"] for score in scores]
        summary["mean_accuracy"] = fmean(accuracies)
        summary["std_accuracy"] = pstdev(accuracies)
    if all("oof/loss" in row for row in scores):
        summary["oof_loss"] = (
            sum(s["oof/loss"] * s["samples"] for s in scores) / summary["samples"]
        )
    fields = list(dict.fromkeys(k for row in scores for k in row))
    write_table(root / "cv_results.csv", scores, fields)
    (root / "cv_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def summarize_oof(results, manifest, root, monitor, aggregation, top_k, metric_config=None):
    """Merge completed folds and report the pooled scores for this run."""
    files = {fold: result.get("oof_path") for fold, result in results.items()}
    missing = [fold for fold, path in files.items() if not path]
    if missing:
        raise ValueError(f"Missing OOF predictions for folds {missing}")
    metrics = {fold: result["metrics"] for fold, result in results.items()}
    checkpoints = {fold: result["inference_path"] for fold, result in results.items()}
    aggregated = {}
    summary = merge_oof(
        files,
        root,
        manifest=manifest,
        aggregation=aggregation,
        top_k=top_k,
        monitor=monitor,
        fold_metrics=metrics,
        metrics=metric_config,
        checkpoints=checkpoints,
    )
    logging.getLogger(__name__).info(
        "CV %s %.5f +/- %.5f (%d/%d samples)",
        monitor,
        summary["mean_score"],
        summary["std_score"],
        summary["samples"],
        len(manifest),
    )
    aggregated["cv/mean"] = torch.tensor(summary["mean_score"])
    aggregated["cv/std"] = torch.tensor(summary["std_score"])
    for key, value in summary["oof_metrics"].items():
        aggregated[f"oof/{key}"] = torch.tensor(value)
    if "oof_loss" in summary:
        aggregated["oof/loss"] = torch.tensor(summary["oof_loss"])
    return aggregated
