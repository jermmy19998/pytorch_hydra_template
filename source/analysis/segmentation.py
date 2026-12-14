"""Review semantic masks at the original image resolution."""


def labels(fo, row):
    return fo.Segmentation(mask_path=row["mask_path"]), fo.Segmentation(
        mask_path=row["prediction_path"]
    )


def evaluate(dataset, settings):
    dataset.default_mask_targets = {i: str(i) for i in range(settings["num_classes"])}
    return dataset.evaluate_segmentations(
        "prediction",
        gt_field="ground_truth",
        eval_key="oof",
        mask_targets=dataset.default_mask_targets,
    )


def error_view(dataset):
    from fiftyone import ViewField as F

    return dataset.match(F("oof_accuracy").exists() & (F("oof_accuracy") < 1)).sort_by(
        "oof_accuracy"
    )
