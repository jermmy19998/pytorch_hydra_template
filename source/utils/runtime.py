"""Seed, configure and construct the PyTorch runtime."""

import json
import logging
import os
import random
import sys
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from hydra.utils import call as initialize
from omegaconf import OmegaConf

from configs import resolved_job
from source.dataset.io import fold_id, training_rows
from source.utils.console import job_log_handler


def build_device(options):
    if options.get("profiler") not in (None, "simple"):
        raise ValueError("Supported profiler: simple")
    accelerator = options.accelerator
    if accelerator in ("auto", "gpu", "cuda"):
        if torch.cuda.is_available():
            return torch.device("cuda", 0)
        if accelerator != "auto":
            raise ValueError("No visible CUDA device")
        accelerator = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(accelerator)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def amp_dtype_for(device, precision):
    dtype = {
        "32": None,
        "32-true": None,
        "16": torch.float16,
        "16-mixed": torch.float16,
        "bf16": torch.bfloat16,
        "bf16-mixed": torch.bfloat16,
    }[str(precision)]
    return torch.bfloat16 if device.type == "cpu" and dtype == torch.float16 else dtype


@contextmanager
def training_flags(options):
    deterministic = options.deterministic
    benchmark = options.get("benchmark", False)
    cudnn = torch.backends.cudnn
    old_flags = cudnn.deterministic, cudnn.benchmark
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        cudnn.deterministic = deterministic
        cudnn.benchmark = benchmark and not deterministic
        torch.use_deterministic_algorithms(deterministic)
        with torch.autograd.set_detect_anomaly(options.get("detect_anomaly", False)):
            yield
    finally:
        cudnn.deterministic, cudnn.benchmark = old_flags
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def build_model(config, *, restore=False):
    """Skip pretrained downloads when loading a complete checkpoint."""
    if restore and "pretrained" in config:
        return initialize(config, pretrained=False)
    return initialize(config)


_accelerator = ContextVar("accelerator", default=None)


def share(value=None):
    """Broadcast one fold configuration or one validation result from the main process."""
    from accelerate.utils import broadcast_object_list

    return broadcast_object_list([value])[0]


def fold_overrides(args):
    """Expand fold shorthand before Hydra interprets commas as a sweep."""
    selectors = [a for a in args if a.startswith(("fold=", "data.folds="))]
    if not selectors:
        return args
    if len(selectors) != 1 or selectors[0].startswith("data."):
        raise ValueError("Use fold=... once, not data.folds")
    arg = selectors[0]
    value = arg.split("=", 1)[1]
    if value.isdecimal() and len(value) > 1 and value.startswith("0"):
        return [f"fold={json.dumps(value)}" if item == arg else item for item in args]
    if value.startswith("[") or "," not in value:
        return args
    parts = value.split(",")
    if any(not item or item.strip() != item for item in parts):
        raise ValueError("Use fold=2, fold=0,3 or fold=all")
    value = json.dumps([fold_id(item) for item in parts], separators=(",", ":"))
    return [f"fold={value}" if item == arg else item for item in args]


def training_cli(main, *, worker=None):
    """Normalize shorthand before Hydra parses overrides."""

    @wraps(main)
    def entry(*args, **kwargs):
        # Accept pre-migration CLI overrides without passing training options to the model.
        overrides = fold_overrides(sys.argv[1:])
        for arg in overrides:
            key = arg.lstrip("+").partition("=")[0]
            if key in ("train", "test", "data.fold", "data.folds"):
                raise SystemExit(
                    f"{key} was removed. Use fold=... and oof=true/false or source/inference.py."
                )
        # Preserve Hydra's Cartesian logger sweep in multirun mode.
        if not {"-m", "--multirun"}.intersection(overrides):
            overrides = [
                f"logger=[{arg[7:]}]"
                if arg.startswith("logger=") and "," in arg and "[" not in arg and "(" not in arg
                else arg
                for arg in overrides
            ]
        sys.argv[1:] = overrides
        if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
            return main(*args, **kwargs)
        from accelerate import Accelerator, DataLoaderConfiguration

        accelerator = Accelerator(
            mixed_precision="no",
            dataloader_config=DataLoaderConfiguration(
                split_batches=True, use_seedable_sampler=True
            ),
        )
        token = _accelerator.set(accelerator)
        try:
            if accelerator.is_main_process:
                result = main(*args, **kwargs)
                share(None)
                return result
            while (jobs := share()) is not None:
                _local_folds([OmegaConf.create(job) for job in jobs], None, worker)
            return None

        finally:
            _accelerator.reset(token)

    return entry


def check_output(cfg):
    if cfg.output_policy not in ("error", "overwrite"):
        raise ValueError("output_policy must be error or overwrite")
    if cfg.output_policy == "error":
        root = Path(cfg.paths.output_dir)
        for pattern in (
            "run.json",
            "fold_*/run.json",
            "checkpoints/*.ckpt",
            "fold_*/checkpoints/*.ckpt",
            "checkpoints.json",
            "fold.csv",
            "fold_*/fold.csv",
            "evaluation.json",
            "oof.csv",
            "csv/metrics.csv",
            "repro/*.zip",
            "fold_*/repro/*.zip",
        ):
            if next(root.glob(pattern), None):
                raise FileExistsError(
                    f"Existing experiment: {root}. Use a new hydra.run.dir or output_policy=overwrite"
                )


def _train_gpu_folds(index, devices, jobs, folder, log_path, worker):
    """Run each assigned fold in a process with a single visible device."""
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[index]
    handlers = [logging.StreamHandler()]
    if log_path:
        file = logging.FileHandler(log_path, encoding="utf-8")
        file.set_name("file")
        handlers.append(file)
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    indices = range(index, len(jobs), len(devices))
    assigned = [OmegaConf.create(jobs[i]) for i in indices]
    results = _local_folds(assigned, None, worker, gpu=devices[index])
    for i, result in zip(indices, results.values(), strict=True):
        torch.save(result, Path(folder) / str(i))


def _local_folds(jobs, rows, worker, *, gpu=None):
    """Select the device once per process and close each fold's loggers independently."""
    accelerator = _accelerator.get()
    options = jobs[0].trainer
    device = accelerator.device if accelerator else build_device(options)
    results = {}
    if rows is None:
        rows = training_rows(jobs[0].data)
    with training_flags(options):
        for job in jobs:
            if gpu is not None:
                logging.getLogger(__name__).info("Training fold %s on GPU %s", job.fold, gpu)
            with ExitStack() as stack:
                results[job.fold] = worker(
                    job,
                    rows,
                    device,
                    stack,
                    accelerator=accelerator,
                    concurrent=gpu is not None,
                    return_objects=len(jobs) == 1
                    and gpu is None
                    and (not accelerator or accelerator.is_main_process),
                )
            if accelerator:
                accelerator.free_memory()
    return results


def run_folds(jobs, rows, worker):
    """Use the same fold loop locally, on DDP ranks and on independent GPUs."""
    accelerator = _accelerator.get()
    count = 0
    if accelerator:
        share([resolved_job(job) for job in jobs])
    elif len(jobs) > 1 and jobs[0].trainer.accelerator in ("auto", "gpu", "cuda"):
        count = min(len(jobs), torch.cuda.device_count())
    if count > 1:
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = mask.split(",")[:count] if mask else list(map(str, range(count)))
        handler = job_log_handler()
        log_path = handler.baseFilename if handler else None
        with TemporaryDirectory() as folder:
            args = (devices, [resolved_job(job) for job in jobs], folder, log_path, worker)
            torch.multiprocessing.spawn(_train_gpu_folds, args, nprocs=count)
            return {
                job.fold: torch.load(Path(folder) / str(i), weights_only=True)
                for i, job in enumerate(jobs)
            }
    return _local_folds(jobs, rows, worker)
