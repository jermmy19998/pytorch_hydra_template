"""Load held-out predictions into a temporary local FiftyOne dataset."""

import sys
from pathlib import Path

import hydra

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs import CONFIG_DIR, EXECUTION_WHITELIST, instantiate
from source.dataset.io import (
    check_groups,
    check_prediction,
    fold_id,
    oof_fold_numbers,
    read_evaluation,
    read_rows,
)


def volume_rows(root, rows):
    check_groups(rows)
    predictions = read_rows(root / "oof_volume.csv", {"sample_id": "id"})
    groups = {}
    for row in rows.values():
        group = groups.setdefault(row["volume_id"], {})
        index = int(row["slice_id"])
        if index in group:
            raise ValueError(f"Duplicate slice_id in volume {row['volume_id']}")
        group[index] = row
    images = {}
    for key, group in groups.items():
        row = group[sorted(group)[len(group) // 2]]
        images[str(key)] = dict(row, target=row.get("volume_target") or row.get("target"))
    return images, predictions


def labels(fo, row):
    prediction = row["prediction"]
    return fo.Classification(label=row["target"]), fo.Classification(
        label=prediction, confidence=row["confidence"]
    )


def error_view(dataset):
    from fiftyone import ViewField as F

    return dataset.match(~F("oof")).sort_by("prediction.confidence", reverse=True)


def load_oof(config):
    if not config.cv_dir:
        raise ValueError("Set cv_dir to a training run with OOF predictions")
    root = Path(config.cv_dir).expanduser()
    settings, rows = read_evaluation(root, required=True)
    if settings.get("task") != "classification":
        raise ValueError("Expected a classification run")
    names = {number: fold for fold, number in oof_fold_numbers(rows).items()}
    if config.level == "volume":
        rows, predictions = volume_rows(root, rows)
    elif config.level == "sample":
        predictions = read_rows(root / "oof.csv", {"sample_id": "id"})
    else:
        raise ValueError("Use level=sample or level=volume for volume classification")
    selected = []
    selected_fold = fold_id(config.fold) if config.fold is not None else None
    for idx, pred in predictions.items():
        if "pred_0" in pred:
            pred["fold"] = names.get(pred["fold"], pred["fold"])
            probs = [float(v) for k, v in pred.items() if k.startswith("pred_")]
            label = probs.index(max(probs))
            pred["prediction"] = str(label)
            pred["confidence"] = probs[label]
        elif "prediction" in pred:
            pred["confidence"] = float(pred[f"prob_{pred['prediction']}"])
        if selected_fold is not None and pred["fold"] != selected_fold:
            continue
        row = rows.get(str(idx) if config.level == "volume" else idx)
        if not pred.get("target"):
            raise ValueError("Missing slice labels; use level=volume")
        check_prediction(idx, row, pred)
        if "filepath" in pred and pred["filepath"] != row.get("filepath"):
            raise ValueError(f"Mismatched filepath: {idx}")
        selected.append({**row, **pred})
    if not selected:
        raise ValueError("No OOF predictions for this fold")
    return settings, selected


def samples(fo, rows, config):
    pool = None
    for row in rows:
        idx = row["sample_id"]
        path = row.get("filepath")
        if not path:
            if pool is None:
                if not config.get("indexed_dataset"):
                    raise ValueError("Provide filepath or configure indexed_dataset for review")
                pool = instantiate(config.indexed_dataset, _partial_=True)(
                    config.data_dir, train=True
                )
            if (
                not isinstance(idx, int)
                or not 0 <= idx < len(pool)
                or int(pool.targets[idx]) != float(row["target"])
            ):
                raise ValueError(f"Invalid indexed sample: {idx}")
            path = Path(config.data_dir) / "analysis_cache" / f"{idx}.png"
            path.parent.mkdir(exist_ok=True)
            pool[idx][0].save(path)
        if str(path).lower().endswith(".npy"):
            raise ValueError("FiftyOne review requires image files")
        sample = fo.Sample(filepath=str(path), source_id=str(idx), fold=str(row["fold"]))
        for field in ("volume_id", "slice_id", "group_id"):
            if row.get(field):
                sample[field] = row[field]
        sample["ground_truth"], sample["prediction"] = labels(fo, row)
        yield sample


def analyze(config):
    _, rows = load_oof(config)
    try:
        import fiftyone as fo
    except ModuleNotFoundError as exc:
        if exc.name != "fiftyone":
            raise
        raise RuntimeError("Install with python -m pip install -e '.[fiftyone]'") from exc

    dataset = fo.Dataset(persistent=False)
    try:
        dataset.add_samples(samples(fo, rows, config))
        metrics = dataset.evaluate_classifications(
            "prediction", gt_field="ground_truth", eval_key="oof"
        ).metrics()
        print(metrics)
        mode = getattr(config, "mode", "errors")
        if mode not in ("errors", "all"):
            raise ValueError("Use mode=errors or mode=all")
        view = error_view(dataset) if mode == "errors" else dataset.view()
        print(f"{mode}: {len(view)}/{len(dataset)} samples")
        if not config.launch:
            print("First sample IDs:", view.limit(10).values("source_id"))
        else:
            fo.launch_app(view, address="127.0.0.1", port=config.port).wait()
        return metrics
    finally:
        dataset.delete()


@hydra.main(
    config_path=str(CONFIG_DIR), config_name="analyze", execution_whitelist=EXECUTION_WHITELIST
)
def main(config):
    analyze(config)


if __name__ == "__main__":
    main()
