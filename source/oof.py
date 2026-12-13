"""CSV-aligned out-of-fold predictions for all tasks."""

import csv
import json
import logging
import os
from collections import Counter
from pathlib import Path
from statistics import fmean, pstdev

import torch

from source import engine
from source.dataset.components.manifest import (
    fold_id,
    identifier,
    read_rows,
    sort_key,
)
from source.engine.aggregation import validation_volumes, volume_metrics

log = logging.getLogger(__name__)


def write_predictions(path, ids, probabilities, *, fold=None, targets=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    regression = probabilities.ndim == 1
    if probabilities.ndim not in (1, 2) or not torch.isfinite(probabilities).all():
        raise ValueError("Expected finite predictions")
    if len(ids) != len(probabilities) or (targets is not None and len(targets) != len(ids)):
        raise ValueError("Sample IDs, probabilities and targets must have equal lengths")
    columns = ["sample_id"]
    if targets is not None:
        columns.extend(["fold", "target"])
    columns.append("prediction")
    if not regression:
        columns.extend(f"prob_{i}" for i in range(probabilities.size(1)))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for i, probs in enumerate(probabilities.tolist()):
            if regression:
                meta = [fold, float(targets[i])] if targets is not None else []
                writer.writerow([ids[i], *meta, probs])
                continue
            meta = (
                [fold, int(targets[i]) if str(targets[i]) else ""] if targets is not None else []
            )
            writer.writerow([ids[i], *meta, probs.index(max(probs)), *probs])


def write_volumes(path, volumes):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        n = len(next(iter(volumes.values()))["probs"])
        writer.writerow(
            [
                "volume_id",
                "fold",
                "target",
                "prediction",
                "num_slices",
                *[f"prob_{i}" for i in range(n)],
            ]
        )
        for key, row in volumes.items():
            writer.writerow(
                [
                    key,
                    row["fold"],
                    row["target"],
                    row["prediction"],
                    row["num_slices"],
                    *row["probs"],
                ]
            )


def save_oof(
    model,
    loader,
    device,
    *,
    criterion,
    meter,
    amp_dtype,
    fold,
    path,
    task="classification",
    aggregation="none",
    top_k=5,
):
    """Use the validation loop on the entire held-out fold in original subset order."""
    records = loader.dataset.records
    if task == "segmentation":
        rows = []

        def save_masks(logits):
            for mask in logits.argmax(1).cpu():
                i = len(rows)
                rows.append(mask_row(Path(path), records[i], mask, i, fold, logits.shape[1]))

        scores = engine.valid_one_epoch(
            model,
            loader,
            criterion,
            device,
            meter=meter,
            amp_dtype=amp_dtype,
            task=task,
            sync_dist=False,
            on_outputs=save_masks,
        )
        if len(rows) != len(records):
            raise ValueError("Incomplete segmentation OOF")
        write_table(Path(path), rows)
        return scores
    scores, predictions, targets = engine.valid_one_epoch(
        model,
        loader,
        criterion,
        device,
        meter=meter,
        amp_dtype=amp_dtype,
        task=task,
        return_predictions=True,
        sync_dist=False,
    )
    if task == "detection":
        write_spatial(path, records, predictions, task, fold=fold)
        return scores
    ids = [r["sample_id"] for r in records]
    if aggregation != "none":
        volumes = validation_volumes(records, predictions, aggregation, top_k)
        scores.update(volume_metrics(volumes))
        write_volumes(Path(path).with_name("oof_volume.csv"), volumes)
        if all(not str(r.get("target", "")) for r in records):
            scores.pop("acc", None)
            targets = [""] * len(ids)
    write_predictions(path, ids, predictions, fold=fold, targets=targets)
    return scores


def merge_oof(
    files,
    output_dir,
    *,
    checkpoints=None,
    fold_metrics=None,
    monitor="val/acc",
    manifest=None,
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
        count = 0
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
                rows[index] = row
                count += 1
        expected = counts[fold]
        if not count or count != expected:
            raise ValueError(f"Incomplete OOF fold {fold}: expected {expected}, got {count}")
        checkpoint = (checkpoints or {}).get(fold)
        if fold_metrics is None and "target" not in columns:
            raise ValueError("Spatial OOF merging requires the original fold metrics")
        if fold_metrics is None and any(r["target"] == "" for r in rows.values()):
            raise ValueError("Volume-only OOF requires volume metrics, not slice accuracy")
        if fold_metrics is None and "prob_0" not in columns:
            errors = [
                float(row["prediction"]) - float(row["target"])
                for row in rows.values()
                if fold_id(row["fold"]) == fold
            ]
            values = {
                "mae": fmean(abs(err) for err in errors),
                "rmse": fmean(err**2 for err in errors) ** 0.5,
            }
            if monitor == "val/acc":
                monitor = "val/mae"
        elif fold_metrics is None:
            # Standalone merges have no validation metrics, only the exported predictions.
            correct = sum(
                row["prediction"] == row["target"]
                for row in rows.values()
                if fold_id(row["fold"]) == fold
            )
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
    with (root / "oof.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows[i] for i in sorted(rows, key=sort_key))
    return summarize_folds(scores, len(manifest), root, monitor)


def summarize_folds(scores, pool_size, root, monitor):
    values = [score["score"] for score in scores]
    summary = {
        "folds": [score["fold"] for score in scores],
        "samples": sum(score["samples"] for score in scores),
        "pool_size": pool_size,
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
    for key in ("mae", "rmse"):
        if f"oof/{key}" in scores[0]:
            power = 2 if key == "rmse" else 1
            pooled = sum(s[f"oof/{key}"] ** power * s["samples"] for s in scores)
            summary[f"oof_{key}"] = (pooled / summary["samples"]) ** (1 / power)
    with (root / "cv_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for row in scores for k in row))
        )
        writer.writeheader()
        writer.writerows(scores)
    (root / "cv_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def aggregate_folds(results, files, root, monitor, manifest, aggregation="none", top_k=5):
    """Average common metrics and report sample-weighted OOF accuracy separately."""
    aggregated = {
        key: torch.stack([r["metrics"][key] for r in results.values()]).mean()
        for key in set.intersection(*(set(r["metrics"]) for r in results.values()))
    }
    paths = {
        str(f): os.path.relpath(r["best_model_path"], root) if r["best_model_path"] else None
        for f, r in results.items()
    }
    if any(paths.values()):
        (root / "checkpoints.json").write_text(
            json.dumps(paths, indent=2) + "\n", encoding="utf-8"
        )
    if files:
        summary = merge_oof(
            files,
            root,
            manifest=manifest,
            monitor=monitor,
            fold_metrics={f: r["metrics"] for f, r in results.items()},
            checkpoints={f: r["best_model_path"] for f, r in results.items()},
        )
        if aggregation != "none":
            from source.engine.aggregation import aggregate

            with (root / "oof.csv").open(encoding="utf-8") as stream:
                raw = list(csv.DictReader(stream))
            volumes = aggregate(
                [manifest[identifier(r["sample_id"])] for r in raw],
                [[float(v) for k, v in r.items() if k.startswith("prob_")] for r in raw],
                aggregation,
                top_k,
            )
            write_volumes(root / "oof_volume.csv", volumes)
            summary["volumes"] = len(volumes)
            for key, value in volume_metrics(volumes).items():
                summary["oof_" + key] = value
                aggregated["oof/" + key] = torch.tensor(value)
            (root / "cv_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
        log.info(
            "CV %s %.5f +/- %.5f (%d/%d samples)",
            monitor,
            summary["mean_score"],
            summary["std_score"],
            summary["samples"],
            len(manifest),
        )
        aggregated["cv/mean"] = torch.tensor(summary["mean_score"])
        aggregated["cv/std"] = torch.tensor(summary["std_score"])
        for key in ("mae", "rmse"):
            if f"oof_{key}" in summary:
                aggregated[f"oof/{key}"] = torch.tensor(summary[f"oof_{key}"])
        if "oof_accuracy" in summary:
            aggregated["oof/acc"] = torch.tensor(summary["oof_accuracy"])
        if "oof_loss" in summary:
            aggregated["oof/loss"] = torch.tensor(summary["oof_loss"])
    return aggregated


def mask_row(path, record, mask, index, fold, classes):
    import numpy as np
    from PIL import Image

    masks = path.with_name(path.stem + "_masks")
    masks.mkdir(exist_ok=True, parents=True)
    with Image.open(record["filepath"]) as image:
        size = image.size
    target = masks / f"{index:08d}.png"
    array = mask.numpy().astype(np.uint8 if classes <= 256 else np.uint16)
    Image.fromarray(array).resize(size, Image.Resampling.NEAREST).save(target)
    keys = ("sample_id", "filepath", "volume_id", "slice_id", "group_id")
    row = {key: record[key] for key in keys if key in record}
    if fold is not None:
        row.update(fold=fold, mask_path=record["mask_path"])
    row["prediction_path"] = str(target.resolve())
    return row


def write_spatial(path, records, predictions, task, *, fold=None):
    """Keep one row per image, including negative images without detections."""
    path = Path(path)
    rows = []
    for index, (record, prediction) in enumerate(zip(records, predictions, strict=True)):
        if task == "segmentation":
            rows.append(
                mask_row(path, record, prediction.argmax(0), index, fold, prediction.shape[0])
            )
            continue
        row = {"sample_id": record["sample_id"], "filepath": record["filepath"]}
        if fold is not None:
            row.update(fold=fold, boxes=record["boxes"], labels=record["labels"])
        for key in ("boxes", "labels", "scores"):
            row["pred_" + key] = json.dumps(prediction[key].tolist(), allow_nan=False)
        rows.append(row)
    write_table(path, rows)


def write_table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
