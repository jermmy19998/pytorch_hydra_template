"""Single-checkpoint and ensemble inference for classification."""

import csv
import json
import logging
import os
from pathlib import Path

import hydra
import rootutils
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from torchvision.datasets.folder import IMG_EXTENSIONS

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))

from hydra.utils import call as initialize

from configs import CONFIG_DIR, PRESETS, TRANSFORMS
from source import engine
from source.dataset.dataset import dataset_constructor
from source.dataset.io import (
    check_groups,
    fold_id,
    read_evaluation,
    read_rows,
    write_predictions,
    write_volumes,
)
from source.dataset.transforms import grayscale_transforms, valid_transform
from source.engine.checkpoint import load_weights
from source.utils.runtime import amp_dtype_for, build_device, build_model

log = logging.getLogger(__name__)


def directory_rows(directory):
    root = Path(directory)
    rows = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in IMG_EXTENSIONS and path.is_file():
            key = path.relative_to(root).as_posix()
            rows[key] = {"sample_id": key, "filepath": str(path)}
    if not rows:
        raise ValueError(f"No supported images under {root}")
    return rows


@torch.inference_mode()
def ensemble(model, loader, paths, device, amp_dtype=None):
    """Keep only one network on the device and accumulate probabilities on CPU."""
    total = None
    model.eval()
    for path in paths:
        load_weights(model, path)
        probs = engine.predict_one_epoch(model, loader, device, amp_dtype=amp_dtype)
        if total is None:
            total = probs
        else:
            total.add_(probs)
    return total.div_(len(paths))


def _checkpoint_index(root):
    """Read a run index, a standalone fold or a legacy CV table."""
    index = root / "checkpoints.json"
    if index.is_file():
        return {fold_id(k): v for k, v in json.loads(index.read_text(encoding="utf-8")).items()}
    if (root / "run.json").is_file() and not (root / "cv_results.csv").exists():
        report = json.loads((root / "run.json").read_text(encoding="utf-8"))
        best = report.get("best_model_path") or report.get("last_model_path")
        if not best:
            raise ValueError("No saved checkpoint in run.json")
        local = root / "checkpoints" / Path(best).name
        return {report["fold"]: str(local.resolve()) if local.is_file() else best}
    with (root / "cv_results.csv").open(newline="", encoding="utf-8") as file:
        return {fold_id(row["fold"]): row["checkpoint"] for row in csv.DictReader(file)}


def resolve_checkpoints(cfg):
    settings = {}
    sources = (cfg.get("ckpt_path"), cfg.get("ckpt_paths"), cfg.get("cv_dir"))
    if sum(value is not None for value in sources) != 1:
        raise ValueError("Set exactly one of ckpt_path, ckpt_paths or cv_dir")
    folds = cfg.get("folds")
    if cfg.get("cv_dir") is not None:
        root = Path(cfg.cv_dir)
        available = _checkpoint_index(root)
        settings, table = read_evaluation(root)
        if table and not {r["fold"] for r in table.values()}.issuperset(available):
            raise ValueError("Checkpoint index disagrees with fold.csv")
        if folds is None:
            folds = list(available)
        if (
            not isinstance(folds, (list, ListConfig))
            or not folds
            or any(type(f) not in (str, int) or not available.get(f) for f in folds)
        ):
            raise ValueError("Requested folds must have saved checkpoints in the run index")
        paths = [root / available[f] for f in folds]
    else:
        if folds is not None:
            raise ValueError("folds requires cv_dir")
        paths = [cfg.ckpt_path] if cfg.get("ckpt_path") is not None else cfg.ckpt_paths
        if (
            not isinstance(paths, (list, ListConfig))
            or not paths
            or not all(isinstance(p, str) and p for p in paths)
        ):
            raise ValueError("Use ckpt_path=file or 'ckpt_paths=[file1,file2]'")
    paths = [Path(p).resolve(strict=True) for p in paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate checkpoint paths")
    return paths, settings


def prediction_data(cfg, settings):
    rows = None
    input_csv, input_dir = cfg.get("input_csv"), cfg.get("input_dir")
    data = cfg.get("data") or OmegaConf.create(PRESETS["data"])
    transforms = cfg.get("transforms", TRANSFORMS)
    kind = settings.get("input_type", data.input_type)
    saved = settings.get("transforms")
    if saved:
        keys = ["valid"]
        if kind != "3d":
            keys.append("rgb" if kind == "rgb" else "grayscale")
        for key in keys:
            if saved.get(key) != transforms[key]:
                raise ValueError(f"Match transforms.{key} to the training configuration")
    if not input_csv and (kind not in ("2d", "rgb") or (kind == "rgb" and not input_dir)):
        raise ValueError("Provide input_csv to preserve the training input type")
    if input_csv or input_dir:
        if input_csv and input_dir:
            raise ValueError("Choose input_dir or input_csv")
        if input_csv:
            rows = read_rows(input_csv, data.columns, require_fold=False, root=data.image_root)
            if all("fold" in row for row in rows.values()):
                check_groups(rows)
        else:
            rows = directory_rows(input_dir)
        data = data.copy()
        data.input_type = kind
        data.image_size = settings.get("image_size", data.image_size)
        data.transforms = transforms
        make_dataset = dataset_constructor(data, rows, predict=True)
        dataset = make_dataset(rows, predict=True, transform=valid_transform(transforms))
        ids = list(rows)
    else:
        dataset = initialize(data.indexed_dataset, _partial_=True)(
            cfg.paths.data_dir,
            train=False,
            transform=grayscale_transforms(transforms, predict=True),
            download=True,
        )
        ids = range(len(dataset))
    make_loader = initialize(data.loader, _partial_=True)
    loader = make_loader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    return loader, ids, rows


def inference(cfg: DictConfig):
    paths, settings = resolve_checkpoints(cfg)
    input_csv = cfg.get("input_csv")
    method = cfg.get("aggregation", "auto")
    if method == "auto":
        method = settings.get("aggregation", "none")
    if method != "none" and not input_csv:
        raise ValueError("Volume aggregation requires input_csv or aggregation=none")
    output = Path(cfg.output_file)
    destinations = [output]
    if method != "none":
        destinations.append(output.with_name(output.stem + "_volume.csv"))
    inputs = [*paths]
    if input_csv:
        inputs.append(Path(input_csv))
    if cfg.get("cv_dir"):
        inputs.extend(
            Path(cfg.cv_dir) / name
            for name in ("fold.csv", "oof.csv", "evaluation.json", "checkpoints.json")
        )
    for dest in destinations:
        if dest.is_symlink() or any(
            dest.resolve() == src.resolve()
            or (dest.exists() and src.exists() and dest.samefile(src))
            for src in inputs
        ):
            raise FileExistsError(f"Refusing to overwrite an input: {dest}")
    loader, ids, rows = prediction_data(cfg, settings)
    device = build_device(cfg.trainer)
    model = build_model(cfg.model, restore=True).to(device)
    dtype = amp_dtype_for(device, cfg.trainer.get("precision", 32))
    probabilities = ensemble(model, loader, paths, device, dtype)
    if method != "none":
        k = cfg.get("top_k") if cfg.get("top_k") is not None else settings.get("top_k", 5)
        from source.engine.aggregation import aggregate

        volumes = aggregate(rows.values(), probabilities.tolist(), method, k, labeled=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_volumes(output.with_name(output.stem + "_volume.csv"), volumes)
    write_predictions(cfg.output_file, ids, probabilities)
    log.info(
        "Wrote %d predictions from %d checkpoint(s) to %s", len(ids), len(paths), cfg.output_file
    )
    return probabilities


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="inference.yaml")
def main(cfg: DictConfig):
    inference(cfg)


if __name__ == "__main__":
    main()
