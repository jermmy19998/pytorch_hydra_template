"""Configure and construct the PyTorch runtime."""

import os
import sys
import warnings
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import (
    GradientAccumulationPlugin,
    is_cuda_available,
    is_mps_available,
)
from omegaconf import OmegaConf

from configs import TRAINING_KEYS, resolved_job


def build_device(options):
    accelerator = options.accelerator
    if accelerator in ("auto", "gpu", "cuda"):
        if is_cuda_available():
            return torch.device("cuda", 0)
        if accelerator != "auto":
            raise ValueError("No visible CUDA device")
        accelerator = "mps" if is_mps_available() else "cpu"
    return torch.device(accelerator)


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


def build_accelerator(options):
    torch.backends.cudnn.benchmark = options.benchmark
    torch.backends.cudnn.deterministic = options.deterministic
    torch.use_deterministic_algorithms(options.deterministic)
    device = build_device(options)
    dtype = amp_dtype_for(device, options.precision)
    precision = {None: "no", torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]
    return Accelerator(
        cpu=device.type == "cpu",
        mixed_precision=precision,
        dataloader_config=DataLoaderConfiguration(split_batches=True),
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=options.accumulate_grad_batches, sync_with_dataloader=False
        ),
    )


def parallel_devices(options, folds):
    if (
        len(folds) < 2
        or options.accelerator not in ("auto", "gpu", "cuda")
        or int(os.environ.get("WORLD_SIZE", "1")) > 1
    ):
        return []
    count = min(torch.cuda.device_count(), len(folds))
    if count < 2:
        return []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible.split(",")[:count] if visible else list(range(count))


def _gpu_worker(rank, devices, jobs, rows, train_fold, folder):
    device = devices[rank]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    accelerator = build_accelerator(OmegaConf.create(jobs[rank]["trainer"]))
    for index in range(rank, len(jobs), len(devices)):
        job = OmegaConf.create(jobs[index])
        print(f"Training fold {job.training.fold} on GPU {device}", file=sys.stderr)
        result = train_fold(job, rows, accelerator, concurrent=True)
        torch.save(result, Path(folder) / f"{index}.pt")
        accelerator.free_memory()


def parallel_folds(devices, jobs, rows, train_fold):
    with TemporaryDirectory() as folder:
        args = (devices, [resolved_job(job) for job in jobs], rows, train_fold, folder)
        torch.multiprocessing.spawn(_gpu_worker, args=args, nprocs=len(devices))
        return {
            job.training.fold: torch.load(Path(folder) / f"{i}.pt", weights_only=True)
            for i, job in enumerate(jobs)
        }


def check_output(config):
    root = Path(config.paths.output_dir)
    if config.output_policy not in ("error", "overwrite"):
        raise ValueError("output_policy must be error or overwrite")
    if config.output_policy == "error" and (root / "evaluation.json").exists():
        raise FileExistsError(f"Training output already exists in {root}")


def fold_overrides(args):
    sweep = "-m" in args or "--multirun" in args
    result = []
    for arg in args:
        key, sep, value = arg.partition("=")
        if key == "data.folds":
            raise ValueError("Use training.fold to select folds")
        if sep and key in ("fold", "training.fold", "logger") and not value.startswith("["):
            parts = value.split(",")
            if not all(parts):
                raise ValueError(f"Empty selection in {arg}")
            if key != "logger":
                parts = [f'"{p}"' if p.isdecimal() and str(int(p)) != p else p for p in parts]
            value = ",".join(parts)
            if len(parts) > 1 and not sweep:
                value = f"[{value}]"
            arg = f"{key}={value}"
        result.append(arg)
    return result


def _training_args(args):
    aliases = {
        "workers": "num_workers",
        "data.num_workers": "num_workers",
        "data.batch_size": "batch_size",
        "optimizer.lr": "lr",
        "optimizer.weight_decay": "weight_decay",
    }
    result = []
    seen = set()
    for arg in fold_overrides(args):
        key, sep, value = arg.partition("=")
        if sep and key.lstrip("+") in ("train", "test"):
            raise SystemExit(f"{key} was removed")
        name = aliases.get(key, key.removeprefix("training."))
        if sep and name in TRAINING_KEYS:
            if name in seen:
                raise SystemExit(f"Duplicate value for training.{name}")
            seen.add(name)
            arg = f"training.{name}={value}"
        result.append(arg)
    return result


def training_cli(main):
    @wraps(main)
    def entry():
        original = sys.argv
        try:
            sys.argv = [original[0], *_training_args(original[1:])]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if int(os.environ.get("RANK", "0")) > 0:
                    # Only rank zero may open the shared Hydra log and configuration files.
                    with TemporaryDirectory() as tmp:
                        sys.argv.append(f"hydra.run.dir={tmp}")
                        return main()
                return main()
        finally:
            sys.argv = original

    return entry
