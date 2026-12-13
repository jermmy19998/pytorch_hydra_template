"""Out-of-fold predictions for single-label classification, indexed by original sample ID."""

import csv
import json
import logging
import os
from functools import wraps
from pathlib import Path
from statistics import fmean, pstdev

import torch
from torch.utils.data import DataLoader

from source.dataset.components.folds import selected_folds
from source.utils.pylogger import current_rank

log = logging.getLogger(__name__)


def write_predictions(path, ids, probabilities, *, fold=None, targets=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if probabilities.ndim != 2 or not torch.isfinite(probabilities).all():
        raise ValueError("Expected finite [samples, classes] probabilities")
    if len(ids) != len(probabilities) or (targets is not None and len(targets) != len(ids)):
        raise ValueError("Sample IDs, probabilities and targets must have equal lengths")
    columns = ["sample_id"]
    if targets is not None:
        columns.extend(["fold", "target"])
    columns += ["prediction", *[f"prob_{i}" for i in range(probabilities.size(1))]]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for i, probs in enumerate(probabilities.tolist()):
            meta = [fold, int(targets[i])] if targets is not None else []
            writer.writerow([ids[i], *meta, probs.index(max(probs)), *probs])


@torch.inference_mode()
def save_oof(model, subset, device, *, fold, batch_size, path):
    """Run on rank zero only; never reuse the sharded or limited validation loader."""
    model.eval()
    targets, predictions = [], []
    for images, labels in DataLoader(subset, batch_size=batch_size, shuffle=False):
        logits = model(images.to(device))
        predictions.append(logits.float().softmax(dim=1).cpu())
        targets.append(labels)
    probs = torch.cat(predictions)
    labels = torch.cat(targets)
    write_predictions(path, subset.indices, probs, fold=fold, targets=labels)
    return (probs.argmax(1) == labels).float().mean().item()


def merge_oof(files, output_dir, *, pool_size, num_folds, checkpoints=None):
    """Merge only the requested folds, never stale files from a previous job."""
    if not files:
        raise ValueError("No OOF files selected")
    rows = {}
    columns = None
    scores = []
    for fold, path in files.items():
        correct = count = 0
        with Path(path).open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if columns is None:
                columns = reader.fieldnames
            if reader.fieldnames != columns:
                raise ValueError("Inconsistent OOF columns")
            for row in reader:
                index = int(row["sample_id"])
                if int(row["fold"]) != fold or not 0 <= index < pool_size or index in rows:
                    raise ValueError(f"Invalid or duplicate OOF sample {index} in fold {fold}")
                rows[index] = row
                count += 1
                correct += row["prediction"] == row["target"]
        expected = pool_size // num_folds + int(fold < pool_size % num_folds)
        if not count or count != expected:
            raise ValueError(f"Incomplete OOF fold {fold}: expected {expected}, got {count}")
        checkpoint = (checkpoints or {}).get(fold)
        scores.append(
            {
                "fold": fold,
                "samples": count,
                "correct": correct,
                "accuracy": correct / count,
                "checkpoint": os.path.relpath(checkpoint, output_dir) if checkpoint else "",
            }
        )
    root = Path(output_dir)
    with (root / "oof.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows[i] for i in sorted(rows))
    return summarize_folds(scores, pool_size, root)


def summarize_folds(scores, pool_size, root):
    accuracies = [score["accuracy"] for score in scores]
    summary = {
        "folds": [score["fold"] for score in scores],
        "samples": sum(score["samples"] for score in scores),
        "pool_size": pool_size,
        "mean_accuracy": fmean(accuracies),
        "std_accuracy": pstdev(accuracies),
    }
    summary["complete"] = summary["samples"] == pool_size
    summary["oof_accuracy"] = sum(score["correct"] for score in scores) / summary["samples"]
    with (root / "cv_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    (root / "cv_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def aggregate_folds(results, files, root, pool_size, num_folds):
    """Average common metrics and report sample-weighted OOF accuracy separately."""
    aggregated = {
        key: torch.stack([r["metrics"][key] for r in results.values()]).mean()
        for key in set.intersection(*(set(r["metrics"]) for r in results.values()))
    }
    if files:
        summary = merge_oof(
            files,
            root,
            pool_size=pool_size,
            num_folds=num_folds,
            checkpoints={f: r["best_model_path"] for f, r in results.items()},
        )
        log.info(
            "CV accuracy %.5f +/- %.5f; OOF %.5f (%d/%d samples)",
            summary["mean_accuracy"],
            summary["std_accuracy"],
            summary["oof_accuracy"],
            summary["samples"],
            pool_size,
        )
        aggregated.update(
            {
                "cv/mean": torch.tensor(summary["mean_accuracy"]),
                "cv/std": torch.tensor(summary["std_accuracy"]),
                "oof/acc": torch.tensor(summary["oof_accuracy"]),
            }
        )
    return aggregated


def with_folds(train):
    """Run all splits in the same process group, keeping only one model at a time."""

    @wraps(train)
    def wrapper(cfg):
        folds = selected_folds(cfg)
        if not folds:
            return train(cfg)

        primary = current_rank() == 0
        root = Path(cfg.paths.output_dir)
        files, results = {}, {}
        pool_size = None
        for fold in folds:
            job = cfg.copy()
            job.data.fold = fold
            folder = root / f"fold_{fold}" if cfg.data.get("folds") is not None else root
            job.paths.output_dir = str(folder)
            if primary:
                folder.mkdir(parents=True, exist_ok=True)
                log.info(
                    "Training fold %d of %d (zero-based) in %s", fold, cfg.data.num_folds, folder
                )
            metrics, objects = train(job)
            if "oof/acc" in metrics:
                files[fold] = folder / "oof.csv"
                pool_size = len(objects["datamodule"].data_val.dataset)
            results[fold] = {"metrics": metrics, "best_model_path": objects["best_model_path"]}
            if len(folds) > 1:
                del objects  # release the previous model and optimizer before creating the next

        aggregated = (
            aggregate_folds(results, files, root, pool_size, cfg.data.num_folds)
            if primary
            else metrics
        )
        return aggregated, objects if len(folds) == 1 else {"cfg": cfg, "folds": results}

    return wrapper
