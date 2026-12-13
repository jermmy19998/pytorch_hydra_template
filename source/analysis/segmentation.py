"""Review aligned, discrete masks at native resolution, independent of model architecture."""

import csv
import itertools
import json

import numpy as np
from scipy import ndimage as ndi

from source.analysis.volumes import normalize, page, review_index
from source.dataset.components.images import plane, read_array, stacks


def mask_metrics(truth, pred, spacing, tolerance):
    if truth.shape != pred.shape or truth.ndim not in (2, 3):
        raise ValueError("Mask shapes must match and have two or three dimensions")
    spacing = np.asarray(spacing if spacing is not None else [1] * truth.ndim, dtype=float)
    if (
        spacing.shape != (truth.ndim,)
        or not np.isfinite(spacing).all()
        or (spacing <= 0).any()
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("Expected positive spacing per axis and nonnegative tolerance")
    truth, pred = truth.astype(bool), pred.astype(bool)
    tp = int((truth & pred).sum())
    fp = int((pred & ~truth).sum())
    fn = int((truth & ~pred).sum())
    union = tp + fp + fn
    if not union:
        hd, sd = 0.0, 1.0
    elif not truth.any() or not pred.any():
        hd, sd = None, 0.0
    else:
        a, b = [m ^ ndi.binary_erosion(m) for m in (truth, pred)]
        distances = np.concatenate(
            [ndi.distance_transform_edt(~u, sampling=spacing)[v] for u, v in ((a, b), (b, a))]
        )
        hd = float(np.percentile(distances, 95))
        sd = float((distances <= tolerance).mean())
    return {
        "dice": 2 * tp / (union + tp) if union else 1.0,
        "iou": tp / union if union else 1.0,
        "fp": fp,
        "fn": fn,
        "hd95": hd,
        "surface_dice": sd,
        "fp_components": ndi.label(pred & ~truth)[1],
        "fn_components": ndi.label(truth & ~pred)[1],
    }


def mask(a, label):
    if not np.equal(a, np.floor(a)).all():
        raise ValueError("Expected discrete masks, not probability maps")
    if label is not None:
        return a == label
    if not np.isin(a, [0, 1, 255]).all():
        raise ValueError("Set mask_class for multi-class masks")
    return a != 0


def read_case(rows, spacing):
    if any(not r.get("mask_path") or not r.get("prediction_path") for r in rows):
        raise ValueError("Provide mask_path and prediction_path in fold.csv")
    keys = ["mask_path", "prediction_path"]
    if all(r.get("filepath") for r in rows):
        keys.append("filepath")
    formats = {r[key].lower().endswith((".nii", ".nii.gz")) for r in rows for key in keys}
    if len(formats) != 1:
        raise ValueError("Do not mix NIfTI with unregistered arrays")
    if True in formats and len(rows) > 1:
        raise ValueError("Provide one aligned 3D NIfTI per volume")
    if True in formats:
        import nibabel as nib

        images = [nib.as_closest_canonical(nib.load(rows[0][k])) for k in keys]
        if any(not np.allclose(im.affine, images[0].affine) for im in images):
            raise ValueError("NIfTI spatial grids differ; align before analysis")
        if spacing is None:
            spacing = list(reversed(images[0].header.get_zooms()))
    arrays = []
    for key in keys:
        values = [
            plane(r)
            if key == "filepath" and not r[key].lower().endswith((".npy", ".nii", ".nii.gz"))
            else read_array(r[key])
            for r in rows
        ]
        arrays.append(np.stack(values) if len(rows) > 1 else values[0])
    if len({a.shape for a in arrays}) != 1:
        raise ValueError("Image, target and predicted mask grids must match")
    return arrays, spacing


def review_masks(cfg, table, out):
    if not table:
        raise ValueError("Segmentation requires manifest or data.fold_csv")
    if cfg.level == "volume" and any(r.get("slice_id") for r in table.values()):
        groups = stacks(table.values())
    else:
        groups = {key: [r] for key, r in table.items()}
    results = {}
    for n, (key, rows) in enumerate(groups.items()):
        if len(rows) > 1 and any(
            int(b["slice_id"]) != int(a["slice_id"]) + 1 for a, b in itertools.pairwise(rows)
        ):
            raise ValueError("Cannot reconstruct a volume with missing slices")
        arrays, spacing = read_case(rows, cfg.spacing)
        truth, pred = [mask(a, cfg.mask_class) for a in arrays[:2]]
        if cfg.level == "volume" and truth.ndim != 3:
            raise ValueError("Volume metrics require a 3D mask or stacked slices")
        if cfg.level == "slice" and truth.ndim != 2:
            raise ValueError("Slice metrics require 2D masks")
        scores = mask_metrics(truth, pred, spacing, cfg.tolerance)
        base = normalize(arrays[2]) if len(arrays) > 2 else np.zeros(truth.shape, dtype="uint8")
        if truth.ndim == 2:
            base, truth, pred = base[None], truth[None], pred[None]
        rgb = np.repeat(base[..., None], 3, axis=-1)
        errors = rgb.copy()
        errors[truth & ~pred] = [0, 180, 255]
        errors[pred & ~truth] = [255, 50, 40]
        gt = rgb.copy()
        gt[truth] = [32, 200, 128]
        prediction = rgb.copy()
        prediction[pred] = [32, 200, 128]
        frames = np.concatenate((rgb, gt, prediction, errors), axis=2)
        folder = out / "views" / str(n)
        ids = (
            [int(r["slice_id"]) for r in rows]
            if rows[0].get("slice_id")
            else list(range(len(frames)))
        )
        preview = page(
            folder, f"{key} | Input / Target / Prediction / Errors (red FP, blue FN)", frames, ids
        )
        results[key] = {
            "fold": rows[0].get("fold"),
            "filepath": preview,
            "viewer": str(folder / "index.html"),
            "spacing": list(map(float, spacing))
            if spacing is not None
            else [1.0] * arrays[0].ndim,
            **scores,
        }
    selected = sorted(results, key=lambda k: results[k]["dice"])
    with (out / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", *results[selected[0]]])
        writer.writeheader()
        for key in selected:
            writer.writerow({"sample_id": key, **results[key]})
    review_index(out, results, selected)
    summary = {
        "mode": cfg.mode,
        "level": cfg.level,
        "samples": len(results),
        "selected": len(selected),
        "tolerance": cfg.tolerance,
        "mask_class": cfg.mask_class,
        "undefined_hd95": sum(r["hd95"] is None for r in results.values()),
    }
    for metric in ("dice", "iou", "surface_dice", "hd95"):
        values = [r[metric] for r in results.values() if r[metric] is not None]
        summary["mean_" + metric] = float(np.mean(values)) if values else None
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Reviewed {len(results)} masks. Reports: {out}")
    if cfg.launch:
        from source.analysis.fiftyone_utils import launch_viewer

        launch_viewer(results, {}, selected, None, cfg.port)
    return summary
