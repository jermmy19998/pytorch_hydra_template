"""Single-checkpoint and ensemble inference for classification."""

import csv
import json
import logging
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from torchvision.datasets.folder import IMG_EXTENSIONS

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs import (
    CONFIG_DIR,
    DEFAULT_NUM_CLASSES,
    EXECUTION_WHITELIST,
    default_preset,
    instantiate,
)
from source import engine
from source.dataset.dataloader import build_loader
from source.dataset.dataset import FoldDataset, dataset_constructor
from source.dataset.io import (
    check_groups,
    fold_id,
    read_evaluation,
    read_rows,
    same_file,
    write_predictions,
    write_volumes,
)
from source.dataset.transforms import valid_transform
from source.engine.checkpoint import load_weights
from source.models.model import build_model
from source.utils.runtime import amp_dtype_for, build_device

log = logging.getLogger(__name__)


def directory_rows(directory):
    root = Path(directory).expanduser()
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


def resolve_checkpoints(config):
    settings = {}
    sources = (config.get("ckpt_path"), config.get("ckpt_paths"), config.get("cv_dir"))
    if sum(value is not None for value in sources) != 1:
        raise ValueError("Set exactly one of ckpt_path, ckpt_paths or cv_dir")
    folds = config.get("folds")
    if config.get("cv_dir") is not None:
        root = Path(config.cv_dir).expanduser()
        available = _checkpoint_index(root)
        settings, table = read_evaluation(root)
        if settings and settings.get("task") != "classification":
            raise ValueError("Expected a classification run")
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
        paths = [config.ckpt_path] if config.get("ckpt_path") is not None else config.ckpt_paths
        if (
            not isinstance(paths, (list, ListConfig))
            or not paths
            or not all(isinstance(p, str) and p for p in paths)
        ):
            raise ValueError("Use ckpt_path=file or 'ckpt_paths=[file1,file2]'")
    paths = [Path(p).expanduser().resolve(strict=True) for p in paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate checkpoint paths")
    return paths, settings


def _prediction_config(config, settings):
    """Apply the saved input shape without changing the caller's Hydra config."""
    config = config.copy()
    if config.get("data") is None:
        config.data = OmegaConf.merge(
            OmegaConf.load(CONFIG_DIR / "schema/schema.yaml"),
            default_preset("data"),
        )
        config.data.batch_size = config.batch_size
        config.data.num_workers = config.num_workers
        config.transforms = config.get("transforms") or default_preset("transforms")
    data = config.data
    data.input_type = settings.get("input_type", data.input_type)
    data.image_size = settings.get("image_size", data.image_size)
    saved = settings.get("transforms")
    if saved and saved.get("valid") != data.transforms.valid:
        raise ValueError("Match transforms.valid to the training configuration")
    return data


def prediction_data(config, settings):
    data = _prediction_config(config, settings)
    input_csv, input_dir = config.get("input_csv"), config.get("input_dir")
    if input_csv and input_dir:
        raise ValueError("Choose input_dir or input_csv")
    if not input_csv and data.input_type not in ("2d", "rgb"):
        raise ValueError("Provide input_csv to preserve the training input type")

    if input_csv:
        rows = read_rows(input_csv, data.columns, require_fold=False, root=data.image_root)
        if all("fold" in row for row in rows.values()):
            check_groups(rows)
    elif input_dir:
        rows = directory_rows(input_dir)
    else:
        if data.input_type != "2d":
            raise ValueError("Provide input_csv or input_dir for RGB images")
        if not data.get("indexed_dataset"):
            raise ValueError("Provide input_dir or input_csv, or configure data.indexed_dataset")
        pool = instantiate(data.indexed_dataset, _partial_=True)(
            config.paths.data_dir, train=False, download=True
        )
        dataset = FoldDataset(None, data, pool=pool, transform=valid_transform(data.transforms))
        return build_loader(dataset, data), dataset.indices, None

    make_dataset = dataset_constructor(data, rows, predict=True)
    dataset = make_dataset(rows, predict=True, transform=valid_transform(data.transforms))
    return build_loader(dataset, data), list(rows), rows


def _check_outputs(config, paths, destinations):
    input_csv = config.get("input_csv")
    inputs = [*paths]
    if input_csv:
        inputs.append(Path(input_csv))
    if config.get("cv_dir"):
        inputs.extend(
            Path(config.cv_dir) / name
            for name in (
                "fold.csv",
                "oof.csv",
                "oof_volume.csv",
                "evaluation.json",
                "checkpoints.json",
                "cv_summary.json",
                "cv_results.csv",
                "run.json",
            )
        )
    for dest in destinations:
        if dest.is_symlink() or any(same_file(dest, src) for src in inputs):
            raise FileExistsError(f"Refusing to overwrite an input: {dest}")


def inference(config: DictConfig):
    paths, settings = resolve_checkpoints(config)
    input_csv = config.get("input_csv")
    method = config.get("aggregation", "auto")
    if method == "auto":
        method = settings.get("aggregation", "none")
    if method != "none" and not input_csv:
        raise ValueError("Volume aggregation requires input_csv or aggregation=none")
    output = Path(config.output_file).expanduser()
    destinations = [output]
    if method != "none":
        destinations.append(output.with_name(output.stem + "_volume.csv"))
    _check_outputs(config, paths, destinations)
    loader, ids, rows = prediction_data(config, settings)
    if rows:
        images = (Path(row["filepath"]) for row in rows.values() if row.get("filepath"))
        for image in images:
            if any(same_file(dest, image) for dest in destinations):
                raise FileExistsError(f"Refusing to overwrite an input image: {image}")
    device = build_device(config.trainer)
    # A model copied out of a training job can still reference its parent settings.
    if "data" not in config:
        config = OmegaConf.merge(
            {"num_classes": DEFAULT_NUM_CLASSES, "data": default_preset("data")}, config
        )
    model = build_model(config.model, restore=True).to(device)
    dtype = amp_dtype_for(device, config.trainer.get("precision", 32))
    probabilities = ensemble(model, loader, paths, device, dtype)
    if method != "none":
        k = config.get("top_k") if config.get("top_k") is not None else settings.get("top_k", 5)
        from source.engine.aggregation import aggregate

        volumes = aggregate(rows.values(), probabilities, method, k, labeled=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_volumes(output.with_name(output.stem + "_volume.csv"), volumes)
    write_predictions(output, ids, probabilities)
    log.info(
        "Wrote %d predictions from %d checkpoint(s) to %s",
        len(ids),
        len(paths),
        config.output_file,
    )
    return probabilities


@hydra.main(
    config_path=str(CONFIG_DIR), config_name="inference", execution_whitelist=EXECUTION_WHITELIST
)
def main(config: DictConfig):
    inference(config)


if __name__ == "__main__":
    main()
