"""Review scalar regression predictions."""


def labels(fo, row):
    return fo.Regression(value=float(row["target"])), fo.Regression(value=float(row["prediction"]))


def evaluate(dataset, settings):
    return dataset.evaluate_regressions(
        "prediction", gt_field="ground_truth", eval_key="oof", metric="absolute_error"
    )


def error_view(dataset):
    from fiftyone import ViewField as F

    return dataset.match(F("oof") > 0).sort_by("oof", reverse=True)
