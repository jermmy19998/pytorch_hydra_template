"""Configure and construct the PyTorch runtime."""

import json
import logging
import os
import sys
import warnings
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import Accelerator, DataLoaderConfiguration, PartialState
from accelerate.utils import (
    GradientAccumulationPlugin,
    broadcast_object_list,
    get_int_from_env,
    is_cuda_available,
    is_mps_available,
    parse_flag_from_env,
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


def share(value=None):
    """Broadcast one fold configuration or one validation result from the main process."""
    return broadcast_object_list([value])[0]


def fold_overrides(args):
    """Expand fold shorthand before Hydra interprets commas as a sweep."""
    from source.dataset.io import fold_id

    selectors = [a for a in args if a.startswith(("fold=", "training.fold=", "data.folds="))]
    if not selectors:
        return args
    if len(selectors) != 1 or selectors[0].startswith("data."):
        raise ValueError("Use fold=... once, not data.folds")
    arg = selectors[0]
    key, value = arg.split("=", 1)
    if value.isdecimal() and len(value) > 1 and value.startswith("0"):
        return [f"{key}={json.dumps(value)}" if item == arg else item for item in args]
    if value.startswith("[") or "," not in value:
        return args
    parts = value.split(",")
    if any(not item or item.strip() != item for item in parts):
        raise ValueError("Use fold=2, fold=0,3 or fold=all")
    value = json.dumps([fold_id(item) for item in parts], separators=(",", ":"))
    return [f"{key}={value}" if item == arg else item for item in args]


def training_cli(main, *, worker=None):
    """Normalize shorthand before Hydra parses overrides."""

    @wraps(main)
    def entry(*args, **kwargs):
        original = sys.argv
        sys.argv = [original[0], *_training_args(original[1:])]
        try:
            with warnings.catch_warnings(action="ignore"):
                if get_int_from_env(["WORLD_SIZE"], 1) <= 1:
                    return main(*args, **kwargs)
                return _distributed_main(main, worker, *args, **kwargs)
        finally:
            sys.argv = original

    return entry


def _training_args(args):
    aliases = {
        "data.batch_size": "batch_size",
        "data.num_workers": "num_workers",
        "workers": "num_workers",
        "optimizer.lr": "lr",
        "optimizer.weight_decay": "weight_decay",
    }
    overrides = []
    supplied = set()
    for arg in fold_overrides(args):
        name, sep, value = arg.partition("=")
        key = aliases.get(name, name.removeprefix("training."))
        if sep and key in TRAINING_KEYS:
            field = f"training.{key}"
            if field in supplied:
                raise SystemExit(f"Set {field} only once")
            supplied.add(field)
            arg = f"{field}={value}"
        overrides.append(arg)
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
    return overrides


def _distributed_main(main, worker, *args, **kwargs):
    state = PartialState(cpu=parse_flag_from_env("ACCELERATE_USE_CPU") or not is_cuda_available())
    try:
        if state.is_main_process:
            result = main(*args, **kwargs)
            share(None)
            return result
        while (jobs := share()) is not None:
            _local_folds([OmegaConf.create(job) for job in jobs], None, worker)
        return None
    finally:
        state.destroy_process_group()


def check_output(config):
    from source.engine.checkpoint import CHECKPOINT_EXTENSIONS

    if config.output_policy not in ("error", "overwrite"):
        raise ValueError("output_policy must be error or overwrite")
    if config.output_policy == "error":
        root = Path(config.paths.output_dir)
        for pattern in (
            "run.json",
            "fold_*/run.json",
            *(f"checkpoints/*{ext}" for ext in CHECKPOINT_EXTENSIONS),
            *(f"fold_*/checkpoints/*{ext}" for ext in CHECKPOINT_EXTENSIONS),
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
        from source.utils.console import JobFormatter

        file = logging.FileHandler(log_path, encoding="utf-8")
        file.set_name("file")
        file.setFormatter(JobFormatter(logging.BASIC_FORMAT))
        handlers.append(file)
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    indices = range(index, len(jobs), len(devices))
    assigned = [OmegaConf.create(jobs[i]) for i in indices]
    results = _local_folds(assigned, None, worker, gpu=devices[index])
    for i, result in zip(indices, results.values(), strict=True):
        torch.save(result, Path(folder) / str(i))


def _local_folds(jobs, rows, worker, *, gpu=None):
    """Select the device once per process and close each fold's loggers independently."""
    options = jobs[0].trainer
    device = (
        PartialState().device if get_int_from_env(["WORLD_SIZE"], 1) > 1 else build_device(options)
    )
    dtype = amp_dtype_for(device, options.precision)
    precision = {None: "no", torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]
    results = {}
    if rows is None:
        from source.dataset.io import read_evaluation

        # Workers consume the exact split frozen by the main process.
        settings, rows = read_evaluation(Path(jobs[0].paths.output_dir), required=True)
        if settings["fold_sha256"] != jobs[0].fold_sha256:
            raise ValueError("Worker fold manifest differs from the training job")
    keep_objects = len(jobs) == 1 and gpu is None
    with warnings.catch_warnings(action="ignore"), training_flags(options):
        for job in jobs:
            if gpu is not None:
                logging.getLogger(__name__).info(
                    "Training fold %s on GPU %s", job.training.fold, gpu
                )
            # A fresh optimizer scaler and tracker lifecycle for every fold.
            accelerator = Accelerator(
                cpu=device.type == "cpu",
                mixed_precision=precision,
                gradient_accumulation_plugin=GradientAccumulationPlugin(
                    num_steps=options.accumulate_grad_batches, sync_with_dataloader=False
                ),
                dataloader_config=DataLoaderConfiguration(
                    split_batches=True, use_seedable_sampler=True, data_seed=job.training.seed
                ),
            )
            if accelerator.device.type != device.type:
                raise ValueError(
                    f"Requested {device.type}, but Accelerate selected {accelerator.device}"
                )
            with ExitStack() as stack:
                stack.callback(accelerator.free_memory)
                results[job.training.fold] = worker(
                    job,
                    rows,
                    accelerator,
                    stack,
                    concurrent=gpu is not None,
                    return_objects=keep_objects and accelerator.is_main_process,
                )
    return results


def run_folds(jobs, rows, worker):
    """Use the same fold loop locally, on DDP ranks and on independent GPUs."""
    count = 0
    if get_int_from_env(["WORLD_SIZE"], 1) > 1:
        share([resolved_job(job) for job in jobs])
    elif len(jobs) > 1 and jobs[0].trainer.accelerator in ("auto", "gpu", "cuda"):
        count = min(len(jobs), torch.cuda.device_count())
    if count > 1:
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = mask.split(",")[:count] if mask else list(map(str, range(count)))
        from source.utils.console import job_log_handler

        handler = job_log_handler()
        log_path = handler.baseFilename if handler else None
        with TemporaryDirectory() as folder:
            args = (devices, [resolved_job(job) for job in jobs], folder, log_path, worker)
            torch.multiprocessing.spawn(_train_gpu_folds, args, nprocs=count)
            return {
                job.training.fold: torch.load(Path(folder) / str(i), weights_only=True)
                for i, job in enumerate(jobs)
            }
    return _local_folds(jobs, rows, worker)
