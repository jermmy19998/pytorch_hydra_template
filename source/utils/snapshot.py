"""Capture the working source tree and the effective settings of one training split."""

import hashlib
import json
import os
import platform
from importlib.metadata import distributions
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import yaml
from omegaconf import OmegaConf

from configs import resolved_job
from source.dataset.io import csv_bytes, digest, resolve_csv, write_rows

ROOT = Path(__file__).resolve().parents[2]


def _sources():
    files = {".project-root": b""}
    for pattern in (
        "source/**/*.py",
        "configs/**/*.yaml",
        "configs/__init__.py",
        "pyproject.toml",
    ):
        for path in sorted(ROOT.glob(pattern)):
            name = path.relative_to(ROOT).as_posix()
            if not path.is_symlink() and not name.startswith("configs/local/"):
                files[name] = path.read_bytes()
    return files


def _replay(config, manifest):
    """Freeze this fold but route all standard outputs to a fresh Hydra run."""
    job = OmegaConf.create(config)
    job.paths.output_dir = "${hydra:runtime.output_dir}"
    job.trainer.default_root_dir = "${paths.output_dir}"
    if OmegaConf.select(job, "callbacks.model_checkpoint") is not None:
        job.callbacks.model_checkpoint.dirpath = "${paths.output_dir}/checkpoints"
    job.replay_checks = {
        key: manifest.get(key) for key in ("data_sha256", "parent_checkpoint_sha256", "world_size")
    }
    if manifest.get("fold_sha256"):
        job.data.fold_csv = "${oc.env:PROJECT_ROOT}/fold.csv"
    job.parallel = False
    if "fold" in job:
        job.fold = [job.fold]
    job.run_id = "replay_${now:%Y%m%d_%H%M%S_%f}"
    job.logger = {
        "csv": {"_target_": "source.engine.loggers.CSVLogger", "save_dir": "${paths.output_dir}"}
    }
    return OmegaConf.to_yaml(job)


def save_snapshot(cfg, data, device, world_size):
    """Capture local source and configuration without consulting version control."""
    config = resolved_job(cfg)
    files = _sources()
    packages = sorted(
        {
            f"{d.name}=={d.version}"
            for d in distributions()
            if d.name and d.name != "torch-hydra-template"
        }
    )
    files["requirements.lock"] = ("\n".join(packages) + "\n").encode()
    files["resolved.yaml"] = yaml.safe_dump(config).encode()
    manifest = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "world_size": world_size,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "environment": {
            k: os.getenv(k)
            for k in (
                "PYTHONHASHSEED",
                "CUBLAS_WORKSPACE_CONFIG",
                "OMP_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        "data_sha256": data.fingerprint() if hasattr(data, "fingerprint") else None,
    }
    if getattr(data, "rows", None):
        files["fold.csv"] = csv_bytes(data.rows)
        manifest["fold_sha256"] = hashlib.sha256(files["fold.csv"]).hexdigest()
        dest = Path(cfg.paths.output_dir) / "fold.csv"
        if dest.resolve() != Path(cfg.data.fold_csv).resolve():
            write_rows(data.rows, dest, overwrite=True)
    if cfg.get("ckpt_path"):
        with open(cfg.ckpt_path, "rb") as f:
            manifest["parent_checkpoint_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    for key, expected in config.get("replay_checks", {}).items():
        if expected != manifest.get(key):
            raise ValueError(
                f"Replay mismatch for {key}: expected {expected}, got {manifest.get(key)}"
            )
    files["configs/replay.yaml"] = _replay(config, manifest).encode()
    manifest["files"] = {
        name: hashlib.sha256(content).hexdigest() for name, content in files.items()
    }
    files["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode()
    digest = hashlib.sha256(files["manifest.json"]).hexdigest()
    path = Path(cfg.paths.output_dir).resolve() / "repro" / f"{digest}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    tmp.replace(path)
    return {
        "snapshot_id": digest,
        "snapshot_path": str(path),
        "model_target": OmegaConf.select(
            cfg, "model.net._target_", default=cfg.model.get("_target_")
        ),
        "metric_target": cfg.metric.meter.get("_target_"),
        "monitor": cfg.metric.monitor,
        "data_sha256": manifest["data_sha256"],
    }


def freeze_manifest(cfg, rows, folds, root):
    """Record the same canonical assignments and evaluation policy for all fold jobs."""
    folders = [root, *(root / f"fold_{fold}" for fold in folds)]
    original = resolve_csv(cfg.data).resolve()
    if any(original == (folder / "fold.csv").resolve() for folder in folders):
        raise ValueError("Choose a run directory separate from the input CSV")
    size = cfg.data.image_size

    settings = {
        "task": "classification",
        "num_classes": cfg.num_classes,
        "transforms": OmegaConf.to_container(cfg.data.transforms, resolve=True),
        "aggregation": cfg.aggregation,
        "top_k": cfg.top_k,
        "fold_sha256": digest(rows),
        "input_type": cfg.data.input_type,
        "image_size": list(size) if hasattr(size, "__iter__") else size,
    }
    metadata = json.dumps(settings, indent=2) + "\n"
    write_rows(rows, root / "fold.csv", overwrite=True)
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "evaluation.json").write_text(metadata, encoding="utf-8")
