"""Single-checkpoint and probability-averaged inference for MNIST classifiers."""

import csv
import json
import logging
import os
from pathlib import Path

import hydra
import rootutils
import torch
from omegaconf import DictConfig, ListConfig
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))

from source import engine
from source.dataset.components.images import CSVImages
from source.dataset.components.manifest import check_groups, digest, fold_id, read_rows
from source.dataset.components.transforms import mnist_transforms
from source.engine.aggregation import aggregate
from source.engine.checkpoint import load_weights
from source.utils.builders import build_device
from source.utils.oof import write_predictions, write_volumes
from source.utils.precision import amp_dtype_for

log = logging.getLogger(__name__)


class InferenceImages(Dataset):
    """No class directories or labels required. Relative paths are stable IDs."""

    def __init__(self, directory):
        self.root = Path(directory)
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        self.files = sorted(
            p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in extensions
        )
        if not self.files:
            raise ValueError(f"No supported images under {self.root}")
        self.ids = [p.relative_to(self.root).as_posix() for p in self.files]
        self.transform = mnist_transforms()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return self.transform(image.convert("L").resize((28, 28)))


@torch.inference_mode()
def ensemble(model, loader, paths, device, amp_dtype=None, task="classification"):
    """Keep only one network on the device and accumulate probabilities on CPU."""
    total = None
    model.eval()
    for path in paths:
        load_weights(model, path)
        probs = engine.predict_one_epoch(model, loader, device, amp_dtype=amp_dtype, task=task)
        if total is None:
            total = probs
        else:
            total.add_(probs)
    return total.div_(len(paths))


def checkpoint_paths(cfg):
    sources = (cfg.get("ckpt_path"), cfg.get("ckpt_paths"), cfg.get("cv_dir"))
    if sum(value is not None for value in sources) != 1:
        raise ValueError("Set exactly one of ckpt_path, ckpt_paths or cv_dir")
    folds = cfg.get("folds")
    if cfg.get("cv_dir") is not None:
        root = Path(cfg.cv_dir)
        index = root / "checkpoints.json"
        if index.is_file():
            available = {
                fold_id(k): v for k, v in json.loads(index.read_text(encoding="utf-8")).items()
            }
        elif (root / "run.json").is_file() and not (root / "cv_results.csv").exists():
            report = json.loads((root / "run.json").read_text(encoding="utf-8"))
            best = report.get("best_model_path") or report.get("last_model_path")
            if not best:
                raise ValueError("No saved checkpoint in run.json")
            local = root / "checkpoints" / Path(best).name
            available = {report["fold"]: str(local.resolve()) if local.is_file() else best}
        else:
            with (root / "cv_results.csv").open(newline="", encoding="utf-8") as file:
                available = {
                    fold_id(row["fold"]): row["checkpoint"] for row in csv.DictReader(file)
                }
        if (root / "evaluation.json").is_file() and not (root / "fold.csv").is_file():
            raise ValueError("Missing saved fold.csv")
        if (root / "fold.csv").exists():
            table = read_rows(root / "fold.csv")
            if (root / "evaluation.json").is_file():
                expected = json.loads((root / "evaluation.json").read_text())["fold_sha256"]
                if digest(table) != expected:
                    raise ValueError("fold.csv has changed since training")
            known = {r["fold"] for r in table.values()}
            if not known.issuperset(available):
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
    return paths


def inference(cfg: DictConfig):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 or cfg.trainer.get("strategy") == "ddp":
        raise ValueError("Use a single process for inference, not torchrun")
    paths = checkpoint_paths(cfg)
    settings = {}
    if cfg.get("cv_dir") and (Path(cfg.cv_dir) / "evaluation.json").is_file():
        settings = json.loads((Path(cfg.cv_dir) / "evaluation.json").read_text())
    method = cfg.get("aggregation", "auto")
    if method == "auto":
        method = settings.get("aggregation", "none")
    if method != "none" and cfg.get("task") == "regression":
        raise ValueError("Volume probability pooling requires classification")
    if settings.get("input_type", "2d") != "2d" and not cfg.get("input_csv"):
        raise ValueError("Provide input_csv to preserve the training input type")
    if method != "none" and not cfg.get("input_csv"):
        raise ValueError("Volume aggregation requires input_csv or aggregation=none")
    if cfg.get("input_csv"):
        if cfg.input_dir:
            raise ValueError("Choose input_dir or input_csv")
        rows = read_rows(
            cfg.input_csv, cfg.data.columns, require_fold=False, root=cfg.data.image_root
        )
        if all("fold" in row for row in rows.values()):
            check_groups(rows)
        dataset = CSVImages(
            rows,
            settings.get("input_type", cfg.data.input_type),
            settings.get("image_size", cfg.data.image_size),
            predict=True,
        )
        ids = list(rows)
    elif cfg.input_dir is not None:
        dataset = InferenceImages(cfg.input_dir)
        ids = dataset.ids
    else:
        dataset = MNIST(
            cfg.paths.data_dir, train=False, transform=mnist_transforms(), download=True
        )
        ids = range(len(dataset))
    loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )
    device = build_device(cfg.trainer)
    model = hydra.utils.instantiate(cfg.model).to(device)
    dtype = amp_dtype_for(device, cfg.trainer.get("precision", 32))
    probabilities = ensemble(
        model, loader, paths, device, dtype, cfg.get("task", "classification")
    )
    if method != "none":
        k = cfg.get("top_k") if cfg.get("top_k") is not None else settings.get("top_k", 5)
        volumes = aggregate(rows.values(), probabilities.tolist(), method, k, labeled=False)
        output = Path(cfg.output_file)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_volumes(output.with_name(output.stem + "_volume.csv"), volumes)
    write_predictions(cfg.output_file, ids, probabilities)
    log.info(
        "Wrote %d predictions from %d checkpoint(s) to %s", len(ids), len(paths), cfg.output_file
    )
    return probabilities


@hydra.main(version_base="1.3", config_path="../configs", config_name="inference.yaml")
def main(cfg: DictConfig):
    inference(cfg)


if __name__ == "__main__":
    main()
