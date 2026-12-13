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

from source.dataset.components.folds import fold_overrides

_TIMEOUT = timedelta(minutes=10)
_session = ContextVar("torchrun_session", default=None)


def device_for(accelerator, local_rank):
    if accelerator == "auto":
        accelerator = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if accelerator in ("gpu", "cuda"):
        if local_rank >= torch.cuda.device_count():
            raise ValueError(f"No visible CUDA device for LOCAL_RANK={local_rank}")
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device(accelerator)


def _run_job(cfg, store, rank, size, job, execute):
    device = device_for(cfg.trainer.accelerator, int(os.environ["LOCAL_RANK"]))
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


def distributed_cli(main, *, worker):
    """Keep Hydra output, logging, experiment selection and Optuna on rank zero."""

    @wraps(main)
    def entry(*args, **kwargs):
        # Accept pre-migration CLI overrides without passing training options to the model.
        overrides = fold_overrides(sys.argv[1:])
        # Older scripts added trainer fields before they had YAML defaults.
        overrides = ["+" + a if a.startswith("+trainer.") else a for a in overrides]
        if any(arg.lstrip("+").partition("=")[0] == "test" for arg in overrides):
            raise SystemExit(
                "The test option was removed. Use oof=true/false for fold training "
                "or train=false ckpt_path=... for checkpoint evaluation."
            )
        # Preserve Hydra's Cartesian logger sweep in multirun mode.
        if not {"-m", "--multirun"}.intersection(overrides):
            overrides = [
                f"logger=[{arg[7:]}]"
                if arg.startswith("logger=") and "," in arg and "[" not in arg and "(" not in arg
                else arg
                for arg in overrides
            ]
        sys.argv[1:] = [
            a.removeprefix("model.")
            if a.startswith(("model.optimizer.", "model.scheduler."))
            else a.replace("model.compile=", "trainer.compile=", 1)
            if a.startswith("model.compile=")
            else a
            for a in overrides
        ]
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
    keys = (
        "optimizer",
        "scheduler",
        "loss",
        "metric",
        "model",
        "data",
        "trainer",
        "callbacks",
        "paths",
        "train",
        "task",
        "aggregation",
        "top_k",
        "ema",
        "ema_decay",
        "swa",
        "swa_start",
        "strict_resume",
        "output_policy",
        "oof",
        "seed",
        "ckpt_path",
    )
    payload = json.dumps(
        {
            key: OmegaConf.to_container(cfg[key], resolve=True)
            if OmegaConf.is_config(cfg[key])
            else cfg[key]
            for key in keys
            if key in cfg
        }
    )
    job = next(jobs)
    store.set(str(job), payload)
    return _run_job(cfg, store, 0, size, job, execute)
