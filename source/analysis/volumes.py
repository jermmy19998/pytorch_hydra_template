"""Reconstruct held-out volumes and export local, scrollable review pages."""

import html
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from source.dataset.components.images import plane, read_array, stacks
from source.dataset.components.manifest import (
    check_groups,
    digest,
    identifier,
    read_rows,
    resolve_csv,
)
from source.engine.aggregation import aggregate


def load_table(cfg):
    root = Path(cfg.cv_dir or (cfg.runs[0] if cfg.runs else "."))
    saved = root / "fold.csv"
    settings = root / "evaluation.json"
    options = (
        json.loads(settings.read_text(encoding="utf-8"))
        if settings.is_file() and (cfg.cv_dir or cfg.runs)
        else {}
    )
    explicit = cfg.manifest or (resolve_csv(cfg.data) if cfg.data.fold_csv != "auto" else None)
    if explicit:
        rows = read_rows(
            explicit, cfg.data.columns, require_fold=not cfg.manifest, root=cfg.data.image_root
        )
    elif (cfg.cv_dir or cfg.runs) and saved.is_file():
        rows = read_rows(saved)
    elif not (cfg.cv_dir or cfg.runs) and resolve_csv(cfg.data):
        rows = read_rows(resolve_csv(cfg.data), cfg.data.columns, root=cfg.data.image_root)
    elif options.get("fold_sha256"):
        raise ValueError("Missing saved fold.csv")
    else:
        return None, options
    if options.get("fold_sha256") and digest(rows) != options["fold_sha256"]:
        raise ValueError("fold.csv has changed since training")
    if (
        (not cfg.manifest or cfg.level == "volume")
        and cfg.mode not in ("duplicates", "leakage")
        and all("fold" in r for r in rows.values())
    ):
        check_groups(rows)
    return rows, options


def normalize(a):
    x = np.asarray(a, dtype=np.float32)
    return ((x - x.min()) * 255 / max(float(np.ptp(x)), 1e-8)).clip(0, 255).astype("uint8")


def page(folder, title, frames, indices, probs=None):
    folder.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(folder / f"{i}.png")
    names = json.dumps(indices)
    values = json.dumps(probs or [])
    text = (
        """<!doctype html><meta charset="utf-8"><title>Volume review</title>
<style>body{background:#101827;color:#eee;text-align:center;font:16px system-ui}img{max-width:95%;height:54vh;object-fit:contain}input,canvas{width:85%;display:block;margin:auto}canvas{height:110px}</style>
<h2>"""
        + html.escape(str(title))
        + """</h2><img id="frame"><p id="label"></p><input type="range" min="0" id="slider"><canvas id="chart" width="1200" height="110"></canvas>
<script>const ids="""
        + names
        + """, probs="""
        + values
        + """;
const slider=document.querySelector('#slider');slider.max=ids.length-1;slider.value=Math.floor(ids.length/2);
function show(){const i=+slider.value;document.querySelector('#frame').src=i+'.png';
document.querySelector('#label').textContent='Slice '+ids[i]+(probs.length?' | Probabilities: '+probs[i].map(x=>x.toFixed(4)).join(' / '):'');
const c=document.querySelector('#chart').getContext('2d');c.clearRect(0,0,1200,110);const x=j=>j*1199/Math.max(1,ids.length-1);
if(probs.length)probs[0].forEach((_,k)=>{c.beginPath();c.strokeStyle=`hsl(${k*137},85%,67%)`;probs.forEach((p,j)=>c.lineTo(x(j),105-100*p[k]));c.stroke()});
c.fillStyle='white';c.fillRect(x(i),0,2,110)}slider.oninput=show;show();</script>"""
    )
    (folder / "index.html").write_text(text, encoding="utf-8")
    return str(folder / f"{len(indices) // 2}.png")


def render(records, out, selected):
    for n, key in enumerate(selected):
        r = records[key]
        items = r.pop("_items", None)
        probs = r.pop("_probs", None)
        if items:
            x = np.stack([plane(row) for row in items])
            indices = [int(row["slice_id"]) for row in items]
        elif r["filepath"].lower().endswith((".nii", ".nii.gz", ".npy")):
            x = plane(r) if str(r.get("slice_id", "")) else read_array(r["filepath"])
            if x.ndim == 2:
                x = x[None]
            indices = list(range(len(x)))
        else:
            continue
        folder = out / "views" / str(n)
        x = normalize(x)
        r["original_path"] = r["filepath"]
        r["filepath"] = page(folder, key, x, indices, probs)
        r["viewer"] = str(folder / "index.html")
        if len(x) > 1:
            for axis, name in [(1, "coronal"), (2, "sagittal")]:
                Image.fromarray(np.take(x, x.shape[axis] // 2, axis=axis)).save(
                    folder / f"{name}.png"
                )
            r["depth"] = len(x)
            text = (folder / "index.html").read_text(encoding="utf-8")
            (folder / "index.html").write_text(
                text
                + '<p>Central orthogonal sections (array axes)</p><img src="coronal.png"><img src="sagittal.png">',
                encoding="utf-8",
            )
    for row in records.values():
        row.pop("_items", None)
        row.pop("_probs", None)


def volume_review(cfg, records, runs, settings):
    if cfg.level == "volume" and not runs and cfg.mode == "dataset":
        if not any(str(r.get("slice_id", "")) for r in records.values()):
            return records, runs
        grouped = stacks(records.values())
        output = {}
        for key, items in grouped.items():
            targets = {r.get("volume_target") for r in items}
            if len(targets) != 1:
                raise ValueError(f"Inconsistent volume_target for {key}")
            output[key] = {
                "volume_id": key,
                "target": targets.pop(),
                "fold": items[0]["fold"],
                "filepath": items[0]["filepath"],
                "num_slices": len(items),
                "_items": items,
            }
        return output, runs
    if not runs or cfg.level != "volume":
        return records, runs
    if all(not str(r.get("slice_id", "")) for r in records.values()):
        if not all(
            r["filepath"].lower().endswith((".npy", ".nii", ".nii.gz"))
            and read_array(r["filepath"]).ndim == 3
            for r in records.values()
        ):
            raise ValueError("Volume review requires 3D inputs or volume_id and slice_id")
        return records, runs
    method = cfg.aggregation if cfg.aggregation != "auto" else settings.get("aggregation", "none")
    if method == "none":
        raise ValueError("Choose aggregation for volume review")
    k = cfg.top_k if cfg.top_k is not None else settings.get("top_k", 5)
    grouped = stacks({**r, "sample_id": idx} for idx, r in records.items())
    output = {}
    reviewed = {}
    for name, run in runs.items():
        volumes = aggregate(records.values(), [run[i]["probs"] for i in records], method, k)
        reviewed[name] = {}
        for volume, items in grouped.items():
            key = identifier(volume)
            row = volumes[key]
            first = items[0]["sample_id"]
            if key not in output:
                output[key] = {
                    "target": row["target"],
                    "fold": row["fold"],
                    "filepath": items[0]["filepath"],
                    "volume_id": volume,
                    "num_slices": len(items),
                    "aggregation": method,
                    "_items": items,
                    "_probs": [run[i["sample_id"]]["probs"] for i in items],
                }
            p = row["probs"]
            y = row["target"]
            reviewed[name][key] = {
                **row,
                "confidence": max(p),
                "correct": row["prediction"] == y,
                "label_error": 1 - p[y],
                "entropy": -sum(v * math.log(v) for v in p if v),
                "snapshot_id": run[first]["snapshot_id"],
            }
    return output, reviewed


def review_index(out, records, selected, runs=None):
    """Link volume pages in error ranking order without embedding private file paths."""
    links = []
    for key in selected:
        record = records[key]
        if not record.get("viewer"):
            continue
        location = Path(record["viewer"]).relative_to(out).as_posix()
        details = [str(key), f"Fold {record.get('fold')}"]
        if "dice" in record:
            details.append(f"Dice {record['dice']:.4f}")
        if runs:
            details.append(f"Target {record['target']}")
            for name, run in runs.items():
                details.append(f"{name}: {run[key]['prediction']} ({run[key]['confidence']:.2%})")
        links.append(f'<li><a href="{location}">{html.escape(" | ".join(details))}</a></li>')
    if links:
        content = (
            '<!doctype html><meta charset="utf-8"><title>Sample review</title><style>body{font:16px/2 system-ui;margin:3em}</style><h1>Sample review</h1><ol>'
            + "".join(links)
            + "</ol>"
        )
        (out / "index.html").write_text(content, encoding="utf-8")
