"""Join OOF predictions to original sample IDs, never CSV positions."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torchvision.datasets import MNIST

from source.dataset.components.folds import stratified_indices
from source.dataset.components.manifest import fold_id, identifier, read_rows


def read_oof(directory):
    root = Path(directory)
    rows = {}
    reports = {}
    with (root / "oof.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = [key for key in reader.fieldnames or [] if key.startswith("prob_")]
        if not columns or columns != [f"prob_{i}" for i in range(len(columns))]:
            raise ValueError("Expected consecutive prob_0 ... prob_N columns")
        for row in reader:
            idx, fold = identifier(row["sample_id"]), fold_id(row["fold"])
            target, pred = (int(row["target"]) if row["target"] else None), int(row["prediction"])
            probs = [float(row[k]) for k in columns]
            if (
                idx in rows
                or (target is not None and not 0 <= target < len(probs))
                or not 0 <= pred < len(probs)
                or not all(0 <= p <= 1 for p in probs)
                or not math.isclose(sum(probs), 1, abs_tol=1e-4)
                or probs[pred] != max(probs)
            ):
                raise ValueError(f"Invalid or duplicate OOF sample {idx} in {root}")
            if fold not in reports:
                path = root / f"fold_{fold}" / "run.json"
                if not path.exists():
                    path = root / "run.json"
                report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                if report.get("fold", fold) != fold:
                    raise ValueError(f"Inconsistent fold metadata in {path}")
                reports[fold] = report
            rows[idx] = {
                "target": target,
                "fold": fold,
                "prediction": pred,
                "confidence": probs[pred],
                "correct": pred == target,
                "label_error": 1 - probs[target] if target is not None else None,
                "entropy": -sum(p * math.log(p) for p in probs if p),
                "snapshot_id": reports[fold].get("snapshot_id"),
                "data_sha256": reports[fold].get("data_sha256"),
                "probs": probs,
            }
    if not rows:
        raise ValueError(f"Empty OOF file in {root}")
    return rows


def image_records(rows):
    records = {}
    for idx, row in rows.items():
        if not row.get("filepath") or not Path(row["filepath"]).is_file():
            raise ValueError(f"Invalid image for sample {idx}")
        record = {
            k: row[k]
            for k in ("filepath", "group_id", "volume_id", "volume_target", "slice_id", "weight")
            if row.get(k)
        }
        record["target"] = int(row["target"]) if row.get("target") else None
        record["fold"] = row.get("fold") if row.get("fold") != "" else None
        records[idx] = record
    return records


def read_manifest(path):
    return image_records(read_rows(path, require_fold=False))


def mnist_records(cfg, ids, table=None):
    """OOF indices address the official training pool, not the legacy 70k split."""
    pool = MNIST(cfg.data.data_dir, train=True, download=True)
    folds = [None] * len(pool)
    if table:
        for idx, row in table.items():
            if (
                type(idx) is not int
                or not 0 <= idx < len(pool)
                or (row.get("target") and int(row["target"]) != int(pool.targets[idx]))
            ):
                raise ValueError(f"Invalid MNIST sample {idx}")
            folds[idx] = row["fold"]
        ids = list(table) if ids is None else ids
    elif cfg.mode == "leakage":
        for fold in range(cfg.data.num_folds):
            _, held_out = stratified_indices(
                pool.targets, fold, cfg.data.num_folds, cfg.data.fold_seed
            )
            for idx in held_out:
                folds[idx] = fold
    digest = hashlib.sha256(pool.data.numpy()).hexdigest()
    cache = Path(cfg.cache_dir).resolve() / digest
    cache.mkdir(parents=True, exist_ok=True)
    records = {}
    for idx in range(len(pool)) if ids is None else ids:
        if not 0 <= idx < len(pool):
            raise ValueError(f"Unknown MNIST sample {idx}")
        path = cache / f"{idx}.png"
        if not path.exists():
            Image.fromarray(pool.data[idx].numpy()).save(path)
        records[idx] = {
            "target": int(pool.targets[idx]),
            "fold": folds[idx],
            **(
                {
                    key: table[idx][key]
                    for key in ("group_id", "volume_id", "slice_id", "volume_target", "weight")
                    if table[idx].get(key)
                }
                if table
                else {}
            ),
            "filepath": str(path),
        }
    return records


def mark_duplicates(records, leakage):
    """Group exact decoded pixel matches and optional subject IDs across folds."""
    groups = defaultdict(list)
    for idx, record in records.items():
        if leakage and record["fold"] is None:
            raise ValueError("Leakage analysis requires a non-negative fold for every sample")
        if record["filepath"].lower().endswith((".npy", ".nii", ".nii.gz")):
            from source.dataset.components.images import plane, read_array

            a = plane(record) if record.get("slice_id") else read_array(record["filepath"])
            digest = hashlib.sha256(str(a.shape).encode())
            digest.update(a.tobytes())
        else:
            with Image.open(record["filepath"]) as image:
                digest = hashlib.sha256(str(image.size).encode())
                digest.update(image.convert("RGB").tobytes())
        if leakage and record.get("volume_id"):
            groups["volume", record["volume_id"]].append(idx)
        groups["pixels", digest.hexdigest()].append(idx)
        if leakage and record.get("group_id"):
            groups["subject", record["group_id"]].append(idx)
    flagged = set()
    for (kind, key), members in groups.items():
        if len(members) < 2 or leakage and len({records[i]["fold"] for i in members}) < 2:
            continue
        for idx in members:
            records[idx][f"{kind}_match"] = key
            flagged.add(idx)
    return flagged
