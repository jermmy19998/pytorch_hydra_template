"""Review classification datasets and out-of-fold predictions independently of training."""

import csv
import json
import os
import sys
from pathlib import Path

import hydra
import numpy as np
import rootutils

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))

from source.analysis.records import image_records, mark_duplicates, mnist_records, read_oof
from source.analysis.volumes import load_table, render, review_index, volume_review
from source.config import CONFIG_DIR
from source.dataset.components.manifest import fold_id, sort_key
from source.engine.aggregation import volume_metrics


def load_runs(cfg):
    if cfg.mode == "compare":
        if not cfg.runs or isinstance(cfg.runs, str) or len(cfg.runs) < 2 or cfg.cv_dir:
            raise ValueError("Use runs=logs/a,logs/b to compare at least two runs")
        paths = cfg.runs
    elif cfg.mode in ("oof", "errors", "mistakes", "hardness"):
        if not cfg.cv_dir or cfg.runs:
            raise ValueError("Specify cv_dir containing oof.csv")
        paths = [cfg.cv_dir]
    elif cfg.mode in ("dataset", "duplicates", "leakage", "embeddings"):
        if cfg.cv_dir or cfg.runs:
            raise ValueError("Use manifest or data settings for dataset-level analysis")
        return {}
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")
    runs = {}
    for n, path in enumerate(paths, 1):
        rows = read_oof(path)
        if runs:
            first = next(iter(runs.values()))
            if rows.keys() != first.keys() or any(
                rows[i]["fold"] != first[i]["fold"]
                or (
                    first[i]["data_sha256"]
                    and rows[i]["data_sha256"]
                    and first[i]["data_sha256"] != rows[i]["data_sha256"]
                )
                or len(rows[i]["probs"]) != len(first[i]["probs"])
                for i in rows
            ):
                raise ValueError(
                    "Compare requires identical sample IDs, folds, data fingerprints and class counts"
                )
        runs[f"pred_{n}" if len(paths) > 1 else "prediction"] = rows
    return runs


def attach_predictions(records, runs):
    results = {}
    for name, rows in runs.items():
        matrix = np.zeros((len(next(iter(rows.values()))["probs"]),) * 2, dtype=int)
        for idx, record in records.items():
            row = rows[idx]
            if record["target"] != row["target"] or record["fold"] not in (None, row["fold"]):
                raise ValueError(f"Target or fold mismatch for sample {idx}")
            record["fold"] = row["fold"]
            matrix[row["target"], row["prediction"]] += 1
            for key in ("correct", "label_error", "entropy", "snapshot_id"):
                record[f"{name}_{key}"] = row[key]
        results[name] = {
            "accuracy": float(matrix.trace() / matrix.sum()),
            "confusion_matrix": matrix.tolist(),
        }
    return results


def select_samples(cfg, records, runs):
    if cfg.mode in ("duplicates", "leakage"):
        cross_fold = cfg.mode == "leakage"
        flagged = mark_duplicates(records, cross_fold)
        if cfg.similarity is not None:
            from source.analysis.embeddings import extract, mark_neighbors

            flagged.update(
                mark_neighbors(records, extract(cfg, records), cfg.similarity, cross_fold)
            )
        return sorted(flagged, key=sort_key)
    if cfg.mode == "compare":
        return [i for i in records if len({rows[i]["prediction"] for rows in runs.values()}) > 1]
    if cfg.mode == "errors":
        rows = runs["prediction"]
        return sorted(
            (
                i
                for i in records
                if not rows[i]["correct"] and rows[i]["confidence"] >= cfg.confidence
            ),
            key=lambda i: -rows[i]["confidence"],
        )
    if cfg.mode in ("hardness", "mistakes"):
        key = "entropy" if cfg.mode == "hardness" else "label_error"
        return sorted(records, key=lambda i: -runs["prediction"][i][key])
    return list(records)


def analyze(cfg):
    if not 0 <= cfg.confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")
    if cfg.mode == "embeddings" and not cfg.ckpt_path:
        raise ValueError("Embeddings require ckpt_path")
    if cfg.similarity is not None and (
        cfg.mode not in ("duplicates", "leakage")
        or not cfg.ckpt_path
        or not 0 < cfg.similarity <= 1
    ):
        raise ValueError("Use similarity in (0, 1] with ckpt_path and mode=duplicates or leakage")
    if cfg.level not in ("sample", "slice", "volume"):
        raise ValueError("Choose level=sample, slice or volume")
    table, settings = load_table(cfg)
    if cfg.mode == "leakage" and cfg.fold is not None:
        raise ValueError("Cross-fold leakage checks require all folds")
    if cfg.level == "slice" and settings.get("input_type") == "3d":
        raise ValueError("Whole-volume predictions cannot be scored as slices")
    out = Path(cfg.paths.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if cfg.fold is not None and table:
        table = {i: r for i, r in table.items() if r.get("fold") == fold_id(cfg.fold)}
        if not table:
            raise ValueError("No rows for requested fold")
    if cfg.mode == "segmentation":
        from source.analysis.segmentation import review_masks

        return review_masks(cfg, table, out)
    runs = load_runs(cfg)
    if cfg.fold is not None:
        for name, rows in runs.items():
            runs[name] = {i: r for i, r in rows.items() if r["fold"] == fold_id(cfg.fold)}
            if not runs[name]:
                raise ValueError("No OOF samples for requested fold")
    ids = sorted(next(iter(runs.values())), key=sort_key) if runs else None
    if table and ids is not None:
        if not table.keys() >= set(ids):
            raise ValueError("Missing OOF sample IDs in image manifest")
        if cfg.level == "volume" or settings.get("fold_sha256"):
            folds = {r["fold"] for r in next(iter(runs.values())).values()}
            if {idx for idx, r in table.items() if r.get("fold") in folds} != set(ids):
                raise ValueError("Incomplete OOF coverage of selected folds")
        table = {i: table[i] for i in ids}
    records = (
        image_records(table)
        if table and any(r.get("filepath") for r in table.values())
        else mnist_records(cfg, ids, table)
    )
    for rows in runs.values():
        for idx, r in records.items():
            if r["fold"] not in (None, rows[idx]["fold"]) or r["target"] != rows[idx]["target"]:
                raise ValueError(f"Target or fold mismatch for sample {idx}")
            r["fold"] = rows[idx]["fold"]
    records, runs = volume_review(cfg, records, runs, settings)
    if runs and any(r["target"] is None for r in records.values()):
        raise ValueError("Missing slice labels; use level=volume with volume_target instead")
    results = attach_predictions(records, runs)
    if cfg.level == "volume":
        for name, rows in runs.items():
            results[name].update(volume_metrics(rows))
    selected = select_samples(cfg, records, runs)
    points = None
    if cfg.mode == "embeddings":
        from source.analysis.embeddings import extract, project

        features = extract(cfg, records)
        points = project(features, cfg.method, cfg.seed)
        np.savez(out / "features.npz", sample_id=list(records), embeddings=features, points=points)
    render(records, out, selected)
    review_index(out, records, selected, runs)
    summary = {
        "mode": cfg.mode,
        "level": cfg.level,
        "samples": len(records),
        "selected": len(selected),
        "results": results,
    }
    if runs:
        for name, path in zip(runs, cfg.runs or [cfg.cv_dir], strict=True):
            results[name]["path"] = str(Path(path).resolve())
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fields = ["sample_id", *sorted({key for row in records.values() for key in row})]
    fields += [f"{name}_{key}" for name in runs for key in ("label", "confidence")]
    with (out / "samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i in selected:
            row = {"sample_id": i, **records[i]}
            for name, predictions in runs.items():
                row[f"{name}_label"] = predictions[i]["prediction"]
                row[f"{name}_confidence"] = predictions[i]["confidence"]
            writer.writerow(row)
    print(f"Selected {len(selected)}/{len(records)} samples. Reports: {out}")
    if cfg.launch and selected:
        from source.analysis.fiftyone_utils import launch_viewer

        try:
            shown = {i: records[i] for i in selected} if points is None else records
            launch_viewer(shown, runs, selected, points, cfg.port)
        except ModuleNotFoundError as exc:
            if exc.name != "fiftyone":
                raise
            raise ImportError(
                'Install with python -m pip install -e ".[fiftyone]" or use launch=false'
            ) from exc
    return summary


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="analyze.yaml")
def _main(cfg):
    analyze(cfg)


def main():
    sys.argv[1:] = [
        f"runs=[{arg[5:]}]"
        if arg.startswith("runs=") and not arg.startswith("runs=[") and "," in arg
        else arg
        for arg in sys.argv[1:]
    ]
    _main()


if __name__ == "__main__":
    main()
