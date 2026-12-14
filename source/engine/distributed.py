"""torchrun owns all processes. Only rank zero runs Hydra (including sweeps)."""

import json
import os
import sys
from contextvars import ContextVar
from datetime import timedelta
from functools import wraps
from itertools import count

import torch
from omegaconf import OmegaConf
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from source.dataset.io import fold_id

_TIMEOUT = timedelta(minutes=10)
_session = ContextVar("torchrun_session", default=None)


def device_for(accelerator, local_rank):
    if accelerator == "auto":
        if torch.cuda.is_available():
            accelerator = "cuda"
        else:
            accelerator = "mps" if torch.backends.mps.is_available() else "cpu"
    if accelerator in ("gpu", "cuda"):
        if local_rank >= torch.cuda.device_count():
            raise ValueError(f"No visible CUDA device for LOCAL_RANK={local_rank}")
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device(accelerator)


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def build_device(options):
    if options.get("strategy") == "ddp" and "LOCAL_RANK" not in os.environ:
        raise ValueError(
            "DDP requires torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp"
        )
    if options.get("strategy", "auto") not in ("auto", "ddp"):
        raise ValueError(f"Unsupported strategy: {options.strategy}")
    if options.get("profiler") not in (None, "simple"):
        raise ValueError("Supported profiler: simple")
    if options.devices not in ("auto", int(os.environ.get("LOCAL_WORLD_SIZE", world_size()))):
        raise ValueError("trainer.devices must match torchrun --nproc-per-node or be auto")
    rank = dist.get_node_local_rank(fallback_rank=0) if dist.is_initialized() else 0
    return device_for(options.accelerator, rank)


def wrap_ddp(model, device, sync_batchnorm=False):
    if world_size() == 1:
        return model
    if sync_batchnorm and device.type == "cuda":
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    return DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None
    )


def _run_job(cfg, store, rank, size, job, execute):
    device = device_for(cfg.trainer.accelerator, dist.get_node_local_rank())
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Distributed training requires CPU or CUDA")
    backend = "nccl" if device.type == "cuda" and dist.is_nccl_available() else "gloo"
    # Give each Hydra trial a fresh key space within the torchrun rendezvous.
    dist.init_process_group(
        backend=backend,
        store=dist.PrefixStore(f"trial/{job}", store),
        rank=rank,
        world_size=size,
        timeout=_TIMEOUT,
    )
    try:
        return execute(cfg)
    finally:
        dist.destroy_process_group()


def fold_overrides(args):
    """Expand fold shorthand before Hydra interprets commas as a sweep."""
    selectors = [a for a in args if a.startswith(("fold=", "data.folds="))]
    if not selectors:
        return args
    if len(selectors) != 1 or selectors[0].startswith("data."):
        raise ValueError("Use fold=... once, not data.folds")
    arg = selectors[0]
    value = arg.split("=", 1)[1]
    if value != "all":
        parts = value.split(",")
        if any(not item or item.strip() != item for item in parts):
            raise ValueError("Use fold=2, fold=0,3 or fold=all")
        value = json.dumps([fold_id(item) for item in parts], separators=(",", ":"))
    return [f"fold={value}" if item == arg else item for item in args]


def distributed_cli(main, *, worker):
    """Keep Hydra output, logging, experiment selection and Optuna on rank zero."""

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
        if int(os.environ.get("WORLD_SIZE", "1")) == 1:
            return main(*args, **kwargs)
        # Use torchrun's env:// store before choosing the backend from the Hydra config.
        rendezvous = dist.rendezvous("env://", timeout=_TIMEOUT)
        store, rank, size = next(rendezvous)
        restart = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
        store = dist.PrefixStore(f"hydra/{restart}", store)
        jobs = count()
        if rank:
            for job in jobs:
                payload = json.loads(store.get(str(job)))
                if payload is None:
                    return None
                _run_job(OmegaConf.create(payload), store, rank, size, job, worker)
        token = _session.set((store, size, jobs))
        try:
            return main(*args, **kwargs)
        finally:
            _session.reset(token)
            store.set(str(next(jobs)), "null")

    return entry


def launch(cfg, execute):
    session = _session.get()
    if session is None:
        return execute(cfg)

    if cfg.get("parallel"):
        raise ValueError("Use python, not torchrun, for parallel=true")
    store, size, jobs = session
    # Omit logger settings and Hydra internals. Workers use rank zero's resolved paths.
    from configs import resolved_fields

    components = ("optimizer", "scheduler", "loss", "metric", "model", "data", "trainer")
    split = ("callbacks", "paths", "fold", "parallel", "aggregation", "top_k")
    averaging = ("ema", "ema_decay", "swa", "swa_start")
    execution = ("strict_resume", "output_policy", "oof", "seed", "ckpt_path")
    payload = json.dumps(resolved_fields(cfg, components + split + averaging + execution))
    job = next(jobs)
    store.set(str(job), payload)
    return _run_job(cfg, store, 0, size, job, execute)
