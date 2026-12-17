"""Capture the working source tree and the effective settings of one training split."""

import hashlib
import json
import logging
import os
import platform
from importlib.metadata import distributions
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from omegaconf import OmegaConf

from configs import resolved_job
from source.dataset.io import csv_bytes
from source.engine.checkpoint import atomic_output
from source.utils.logging import redact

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
            if path.is_file() and path.resolve() == path:
                files[name] = path.read_bytes()
    return files


def _replay(config, manifest):
    """Freeze this fold but route all standard outputs to a fresh Hydra run."""
    job = OmegaConf.create(config)
    job.paths.output_dir = "${hydra:runtime.output_dir}"
    if OmegaConf.select(job, "callbacks.model_checkpoint") is not None:
        job.callbacks.model_checkpoint.dirpath = "${paths.output_dir}/checkpoints"
    job.replay_checks = {
        key: manifest.get(key) for key in ("data_sha256", "parent_checkpoint_sha256")
    }
    if manifest.get("fold_sha256"):
        job.data.fold_csv = "${oc.env:PROJECT_ROOT}/fold.csv"
        job.data.columns = {}
        job.data.image_root = None
    if "training" in job:
        job.training.fold = [job.training.fold]
    job.run_id = "replay_${now:%Y%m%d_%H%M%S_%f}"
    job.logger = {
        "csv": {"_target_": "source.utils.logging.CSVLogger", "save_dir": "${paths.output_dir}"}
    }
    return OmegaConf.to_yaml(job)


def save_snapshot(config, data, device, *, data_sha256=None):
    """Capture local source and configuration without consulting version control."""
    resolved_config = redact(resolved_job(config))
    files = _sources()
    packages = sorted(
        {
            f"{d.name}=={d.version}"
            for d in distributions()
            if d.name and d.name != "torch-hydra-template"
        }
    )
    files["requirements.lock"] = ("\n".join(packages) + "\n").encode()
    files["resolved.yaml"] = OmegaConf.to_yaml(resolved_config, sort_keys=True).encode()
    manifest = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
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
        "data_sha256": data_sha256,
    }
    if getattr(data, "rows", None):
        files["fold.csv"] = csv_bytes(data.rows)
        manifest["fold_sha256"] = hashlib.sha256(files["fold.csv"]).hexdigest()
    if config.get("ckpt_path"):
        with open(config.ckpt_path, "rb") as f:
            manifest["parent_checkpoint_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    for key, expected in resolved_config.get("replay_checks", {}).items():
        if expected != manifest.get(key):
            raise ValueError(
                f"Replay mismatch for {key}: expected {expected}, got {manifest.get(key)}"
            )
    files["configs/replay.yaml"] = _replay(resolved_config, manifest).encode()
    manifest["files"] = {
        name: hashlib.sha256(content).hexdigest() for name, content in files.items()
    }
    files["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode()
    digest = hashlib.sha256(files["manifest.json"]).hexdigest()
    path = Path(config.paths.output_dir).resolve() / "repro" / f"{digest}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as tmp, ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    logging.getLogger(__name__).info("📷 Saved snapshot to %s", path)

    return {
        "snapshot_id": digest,
        "snapshot_path": str(path),
        "model_target": config.model.get("_target_"),
        "metric_targets": {
            name: node["_target_"]
            for name, node in resolved_config["metric"].items()
            if isinstance(node, dict) and "_target_" in node
        },
        "monitor": config.metric.monitor,
        "data_sha256": manifest["data_sha256"],
    }
