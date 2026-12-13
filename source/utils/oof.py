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

from source import engine
from source.dataset.components.folds import selected_folds
from source.dataset.components.manifest import (
    digest,
    fold_id,
    identifier,
    read_rows,
    sort_key,
    training_rows,
    write_rows,
)
from source.engine.aggregation import validation_volumes, volume_metrics
from source.utils import parallel
from source.utils.pylogger import current_rank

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
    subset,
    device,
    *,
    criterion,
    meter,
    amp_dtype,
    fold,
    batch_size,
    path,
    task="classification",
    loader=None,
    aggregation="none",
    top_k=5,
):
    """Use the validation loop on the entire held-out fold in original subset order."""
    if loader is None:
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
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
    records = getattr(subset, "records", None)
    ids = [r["sample_id"] for r in records] if records else subset.indices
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
    pool_size,
    num_folds,
    checkpoints=None,
    fold_metrics=None,
    monitor="val/acc",
    manifest=None,
):
    """Merge only the requested folds, never stale files from a previous job."""
    if not files:
        raise ValueError("No OOF files selected")
    if manifest is None and (Path(output_dir) / "fold.csv").is_file():
        manifest = read_rows(Path(output_dir) / "fold.csv")
    if manifest:
        from collections import Counter

        counts = Counter(r["fold"] for r in manifest.values())
        pool_size = len(manifest)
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
                valid = (
                    (index in manifest and manifest[index]["fold"] == fold)
                    if manifest
                    else type(index) is int and 0 <= index < pool_size
                )
                if fold_id(row["fold"]) != fold or not valid or index in rows:
                    raise ValueError(f"Invalid or duplicate OOF sample {index} in fold {fold}")
                rows[index] = row
                count += 1
        expected = (
            counts[fold]
            if manifest
            else pool_size // num_folds + int(fold < pool_size % num_folds)
        )
        if not count or count != expected:
            raise ValueError(f"Incomplete OOF fold {fold}: expected {expected}, got {count}")
        checkpoint = (checkpoints or {}).get(fold)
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
    return summarize_folds(scores, pool_size, root, monitor)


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


def aggregate_folds(
    results, files, root, pool_size, num_folds, monitor, manifest=None, aggregation="none", top_k=5
):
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
            pool_size=pool_size,
            num_folds=num_folds,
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
            pool_size,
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


def with_folds(train):
    """Schedule independent folds and merge their predictions in selection order."""

    @wraps(train)
    def wrapper(cfg):
        # A spawned GPU process receives a single, already configured split.
        if parallel.assigned_gpu is not None:
            return train(cfg)
        manifest = training_rows(cfg.data)
        folds = selected_folds(cfg, manifest)
        devices = parallel.fold_devices(cfg, folds) if cfg.get("parallel") else []
        if not folds:
            return train(cfg)

        primary = current_rank() == 0
        root = Path(cfg.paths.output_dir)
        if manifest is None and cfg.data._target_.endswith("MNISTDataModule"):
            from source.dataset.components.folds import mnist_rows

            if primary:
                manifest = mnist_rows(cfg.data)
        frozen = root / "fold.csv"
        if manifest and primary:
            from source.dataset.components.manifest import resolve_csv

            original = resolve_csv(cfg.data)
            destinations = [frozen, *(root / f"fold_{key}" / "fold.csv" for key in folds)]
            if original and any(original.resolve() == p.resolve() for p in destinations):
                raise ValueError("Choose a run directory separate from the input CSV")
            write_rows(manifest, frozen, overwrite=True)
            settings = {
                "aggregation": cfg.aggregation,
                "top_k": cfg.top_k,
                "fold_sha256": digest(manifest),
                "input_type": cfg.data.input_type,
                "image_size": list(cfg.data.image_size)
                if hasattr(cfg.data.image_size, "__iter__")
                else cfg.data.image_size,
            }
            (root / "evaluation.json").write_text(
                json.dumps(settings, indent=2) + "\n", encoding="utf-8"
            )
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            if not primary and frozen.exists():
                manifest = read_rows(frozen)
        jobs = []
        for fold in folds:
            job = cfg.copy()
            if manifest:
                job.data.fold_csv = str(frozen.resolve())
                job.data.columns = None
                job.data.image_root = None
                job.data.num_folds = len({r["fold"] for r in manifest.values()})
            job.data.fold = fold
            job.data.folds = None
            if devices:
                job.trainer.accelerator = "gpu"
            folder = root / f"fold_{fold}" if cfg.data.get("fold") is None else root
            job.paths.output_dir = str(folder)
            if primary:
                folder.mkdir(parents=True, exist_ok=True)
                if manifest and folder != root:
                    (folder / "evaluation.json").write_text(
                        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
                    )
            jobs.append(job)

        outputs = parallel.parallel_folds(jobs, devices) if len(devices) > 1 else None
        files, results = {}, {}
        pool_size = None
        for i, job in enumerate(jobs):
            fold = job.data.fold
            if outputs is not None:
                metrics, path, size = outputs[i]
            else:
                if primary:
                    log.info("Training fold %s in %s", fold, job.paths.output_dir)
                metrics, objects = train(job)
                path = objects["inference_path"]
                size = (
                    len(objects["datamodule"].data_val.dataset)
                    if any(k.startswith("oof/") for k in metrics)
                    else None
                )
                if len(folds) > 1:
                    del objects
            if size is not None:
                files[fold] = Path(job.paths.output_dir) / "oof.csv"
                pool_size = len(manifest) if manifest else size
            results[fold] = {"metrics": metrics, "best_model_path": path}

        aggregated = (
            aggregate_folds(
                results,
                files,
                root,
                pool_size,
                cfg.data.num_folds,
                cfg.metric.monitor,
                manifest,
                cfg.aggregation,
                cfg.top_k,
            )
            if primary
            else metrics
        )
        return aggregated, objects if len(folds) == 1 else {"cfg": cfg, "folds": results}

    return wrapper
