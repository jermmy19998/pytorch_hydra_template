"""Load held-out predictions into a temporary local FiftyOne dataset."""

import json
import math
import os
from pathlib import Path

import hydra
import rootutils

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))

from source.analysis import classification, detection, regression, segmentation
from source.config import CONFIG_DIR
from source.folds import check_groups, digest, fold_id, read_rows

TASKS = {
    "classification": classification,
    "regression": regression,
    "segmentation": segmentation,
    "detection": detection,
}


def load_oof(cfg):
    if not cfg.cv_dir:
        raise ValueError("Set cv_dir to a training run with OOF predictions")
    root = Path(cfg.cv_dir).expanduser()
    settings = json.loads((root / "evaluation.json").read_text())
    manifest = root / "fold.csv"
    if not manifest.exists() and root.name.startswith("fold_"):
        manifest = root.parent / "fold.csv"
    rows = read_rows(manifest)
    if digest(rows) != settings["fold_sha256"]:
        raise ValueError("The training fold.csv has changed")
    check_groups(rows)
    if settings["task"] not in TASKS:
        raise ValueError("Unsupported review task")
    if cfg.level == "volume" and settings["task"] == "classification":
        rows, predictions = classification.volume_rows(root, rows)
    elif cfg.level == "sample":
        predictions = read_rows(root / "oof.csv")
    else:
        raise ValueError("Use level=sample or level=volume for volume classification")
    selected = []
    for idx, pred in predictions.items():
        if cfg.fold is not None and pred["fold"] != fold_id(cfg.fold):
            continue
        row = rows.get(str(idx) if cfg.level == "volume" else idx)
        if not row or row["fold"] != pred["fold"]:
            raise ValueError(f"Unknown sample or mismatched fold: {idx}")
        for field in ("filepath", "mask_path", "boxes", "labels"):
            if field in pred and pred[field] != row.get(field):
                raise ValueError(f"Mismatched {field}: {idx}")
        if "target" in pred:
            if not pred["target"]:
                raise ValueError("Missing slice labels; use level=volume")
            if row.get("target") and not math.isclose(
                float(pred["target"]), float(row["target"]), rel_tol=1e-6
            ):
                raise ValueError(f"Mismatched target: {idx}")
        selected.append({**row, **pred})
    if not selected:
        raise ValueError("No OOF predictions for this fold")
    return settings, selected


def samples(fo, rows, task, data_dir):
    pool = None
    for row in rows:
        idx = row["sample_id"]
        path = row.get("filepath")
        if not path:
            from torchvision.datasets import MNIST

            if pool is None:
                pool = MNIST(data_dir, train=True)
            if (
                not isinstance(idx, int)
                or not 0 <= idx < len(pool)
                or int(pool.targets[idx]) != float(row["target"])
            ):
                raise ValueError(f"Invalid MNIST sample: {idx}")
            path = Path(data_dir) / "analysis_cache" / f"{idx}.png"
            path.parent.mkdir(exist_ok=True)
            pool[idx][0].save(path)
        if str(path).lower().endswith((".npy", ".nii", ".nii.gz")):
            raise ValueError("FiftyOne review requires 2D image files, not raw volumes")
        sample = fo.Sample(filepath=str(path), source_id=str(idx), fold=str(row["fold"]))
        for field in ("volume_id", "slice_id", "group_id"):
            if row.get(field):
                sample[field] = row[field]
        sample["ground_truth"], sample["prediction"] = task.labels(fo, row)
        yield sample


def analyze(cfg):
    settings, rows = load_oof(cfg)
    try:
        import fiftyone as fo
    except ModuleNotFoundError as exc:
        if exc.name != "fiftyone":
            raise
        raise RuntimeError("Install with python -m pip install -e '.[fiftyone]'") from exc

    task = TASKS[settings["task"]]
    dataset = fo.Dataset(persistent=False)
    try:
        dataset.add_samples(samples(fo, rows, task, cfg.paths.data_dir))
        metrics = task.evaluate(dataset, settings).metrics()
        print(metrics)
        mode = getattr(cfg, "mode", "errors")
        if mode not in ("errors", "all"):
            raise ValueError("Use mode=errors or mode=all")
        view = task.error_view(dataset) if mode == "errors" else dataset.view()
        print(f"{mode}: {len(view)}/{len(dataset)} samples")
        if not cfg.launch:
            print("First sample IDs:", view.limit(10).values("source_id"))
        else:
            fo.launch_app(view, address="127.0.0.1", port=cfg.port).wait()
        return metrics
    finally:
        dataset.delete()


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="analyze")
def main(cfg):
    analyze(cfg)


if __name__ == "__main__":
    main()
