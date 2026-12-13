"""Optional viewer. All data stays in a temporary local FiftyOne dataset."""

import numpy as np


def create_dataset(records, runs, points=None):
    import fiftyone as fo

    def samples():
        for idx, record in records.items():
            sample = fo.Sample(
                filepath=record["filepath"],
                source_id=str(idx),
                ground_truth=fo.Classification(label=str(record["target"]))
                if record.get("target") is not None
                else None,
            )
            for key, value in record.items():
                if key not in ("filepath", "target") and value is not None:
                    sample[key] = (
                        str(value) if key in ("fold", "nearest_id", "volume_id") else value
                    )
            for name, rows in runs.items():
                row = rows[idx]
                # Log probabilities recover the original softmax without needing raw logits.
                sample[name] = fo.Classification(
                    label=str(row["prediction"]),
                    confidence=row["confidence"],
                    logits=np.log(np.clip(row["probs"], 1e-30, 1)),
                )
            yield sample

    dataset = fo.Dataset(persistent=False)
    dataset.add_samples(samples())
    for name in runs:
        dataset.evaluate_classifications(name, gt_field="ground_truth", eval_key=f"eval_{name}")
    if points is not None:
        import fiftyone.brain as fob

        fob.compute_visualization(dataset, points=points, brain_key="features")
    return dataset


def launch_viewer(records, runs, selected, points, port):
    import fiftyone as fo

    dataset = create_dataset(records, runs, points)
    if list(records) == selected:
        view = dataset.view()
    else:
        by_id = dict(zip(dataset.values("source_id"), dataset.values("id"), strict=True))
        view = dataset.select([by_id[str(i)] for i in selected], ordered=True)
    session = fo.launch_app(view, address="127.0.0.1", port=port)
    print(f"FiftyOne: http://127.0.0.1:{port}")
    session.wait()
