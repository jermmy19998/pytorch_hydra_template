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
    fold_id,
    identifier,
    read_rows,
    sort_key,
    write_predictions,
    write_table,
    write_volumes,
)


def generate_oof(
    model,
    loader,
    records,
    *,
    fold,
    output_dir,
    aggregation="none",
    top_k=5,
    objective="loss",
    **batch,
):
    """Predict every held-out sample in manifest order, independently of epoch limits."""
    scores, probabilities, targets = engine.valid_one_epoch(
        model, loader, return_predictions=True, **batch
    )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if aggregation != "none":
        from source.engine.aggregation import evaluate_volumes

        scores, volumes, volume_only = evaluate_volumes(
            records, probabilities, scores, aggregation, top_k, objective
        )
        if volume_only:
            targets = [""] * len(records)
        write_volumes(root / "oof_volume.csv", volumes)
    path = root / "oof.csv"
    ids = [row["sample_id"] for row in records]
    write_predictions(path, ids, probabilities, fold=fold, targets=targets)
    return scores, str(path)


def merge_oof(
    files,
    output_dir,
    *,
    checkpoints=None,
    fold_metrics=None,
    monitor="val/acc",
    manifest=None,
    aggregation="none",
    top_k=5,
):
    """Merge only the requested folds, never stale files from a previous job."""
    if not files:
        raise ValueError("No OOF files selected")
    if manifest is None:
        manifest = read_rows(Path(output_dir) / "fold.csv")
    counts = Counter(r["fold"] for r in manifest.values())
    rows = {}
    columns = None
    scores = []
    for fold, path in files.items():
        count = correct = 0
        with Path(path).open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if columns is None:
                columns = reader.fieldnames
            if reader.fieldnames != columns:
                raise ValueError("Inconsistent OOF columns")
            for row in reader:
                index = identifier(row["sample_id"])
                valid = index in manifest and manifest[index]["fold"] == fold
                if fold_id(row["fold"]) != fold or not valid or index in rows:
                    raise ValueError(f"Invalid or duplicate OOF sample {index} in fold {fold}")
                if fold_metrics is None and "target" in row:
                    if row["target"] == "":
                        raise ValueError(
                            "Volume-only OOF requires volume metrics, not slice accuracy"
                        )
                    correct += row.get("prediction") == row["target"]
                rows[index] = row
                count += 1
        expected = counts[fold]
        if not count or count != expected:
            raise ValueError(f"Incomplete OOF fold {fold}: expected {expected}, got {count}")
        checkpoint = (checkpoints or {}).get(fold)
        if not {"target", "prediction", "prob_0"}.issubset(columns):
            raise ValueError("Expected classification OOF columns")
        if fold_metrics is None:
            values = {"acc": correct / count}
        else:
            values = {
                k.removeprefix("oof/"): float(v)
                for k, v in fold_metrics[fold].items()
                if k.startswith("oof/")
            }
        result = {
            "fold": fold,
            "samples": count,
            "score": values[monitor.removeprefix("val/")],
            "checkpoint": os.path.relpath(checkpoint, output_dir) if checkpoint else "",
        }
        result.update({f"oof/{k}": v for k, v in values.items()})
        if "acc" in values:
            result.update(correct=round(values["acc"] * count), accuracy=values["acc"])
        scores.append(result)
    root = Path(output_dir)
    ordered = sorted(rows, key=sort_key)
    write_table(root / "oof.csv", (rows[i] for i in ordered), columns)
    extra = {}
    if aggregation != "none":
        from source.engine.aggregation import aggregate, volume_metrics

        probs = [key for key in columns if key.startswith("prob_")]
        volumes = aggregate(
            [manifest[i] for i in ordered],
            [[float(rows[i][key]) for key in probs] for i in ordered],
            aggregation,
            top_k,
        )
        write_volumes(root / "oof_volume.csv", volumes)
        extra["volumes"] = len(volumes)
        extra.update({f"oof_{k}": v for k, v in volume_metrics(volumes).items()})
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
    if "accuracy" in scores[0]:
        accuracies = [score["accuracy"] for score in scores]
        summary["mean_accuracy"] = fmean(accuracies)
        summary["std_accuracy"] = pstdev(accuracies)
        summary["oof_accuracy"] = sum(score["correct"] for score in scores) / summary["samples"]
    if "oof/loss" in scores[0]:
        summary["oof_loss"] = (
            sum(s["oof/loss"] * s["samples"] for s in scores) / summary["samples"]
        )
    fields = list(dict.fromkeys(k for row in scores for k in row))
    write_table(root / "cv_results.csv", scores, fields)
    (root / "cv_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def summarize_oof(results, manifest, root, monitor, aggregation, top_k):
    """Merge completed folds and report the pooled scores for this run."""
    files = {
        fold: result["oof_path"] for fold, result in results.items() if result.get("oof_path")
    }
    metrics = {fold: result["metrics"] for fold, result in results.items()}
    checkpoints = {fold: result["inference_path"] for fold, result in results.items()}
    aggregated = {}
    if files:
        summary = merge_oof(
            files,
            root,
            manifest=manifest,
            aggregation=aggregation,
            top_k=top_k,
            monitor=monitor,
            fold_metrics=metrics,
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
        for key, value in summary.items():
            if key in ("oof_accuracy", "oof_loss") or key.startswith("oof_volume_"):
                metric = "acc" if key == "oof_accuracy" else key.removeprefix("oof_")
                aggregated[f"oof/{metric}"] = torch.tensor(value)
    return aggregated
