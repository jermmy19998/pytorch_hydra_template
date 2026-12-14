"""Review image or volume classification predictions."""

from source.folds import read_rows
from source.utils.volumes import stacks


def volume_rows(root, rows):
    predictions = read_rows(root / "oof_volume.csv", {"sample_id": "volume_id"})
    images = {
        str(key): dict(
            slices[len(slices) // 2],
            target=slices[0].get("volume_target") or slices[0].get("target"),
        )
        for key, slices in stacks(rows.values()).items()
    }
    return images, predictions


def labels(fo, row):
    prediction = row["prediction"]
    return fo.Classification(label=row["target"]), fo.Classification(
        label=prediction, confidence=float(row[f"prob_{prediction}"])
    )


def evaluate(dataset, settings):
    return dataset.evaluate_classifications("prediction", gt_field="ground_truth", eval_key="oof")


def error_view(dataset):
    from fiftyone import ViewField as F

    return dataset.match(~F("oof")).sort_by("prediction.confidence", reverse=True)
