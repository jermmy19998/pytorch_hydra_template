"""Single-node distributed execution. The calling process owns rank zero and all I/O."""

import random
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from omegaconf import OmegaConf
from torch import distributed as dist


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def device_for(accelerator, rank):
    if accelerator == "auto":
        accelerator = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if accelerator in ("gpu", "cuda"):
        torch.cuda.set_device(rank)
        return torch.device("cuda", rank)
    return torch.device(accelerator)


@contextmanager
def process_group(rank, size, url, accelerator):
    device = device_for(accelerator, rank)
    backend = "nccl" if device.type == "cuda" and dist.is_nccl_available() else "gloo"
    dist.init_process_group(
        backend, init_method=url, rank=rank, world_size=size, timeout=timedelta(minutes=5)
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


def _worker(rank, url, config):
    from src.engine.run import execute

    cfg = OmegaConf.create(config)
    with process_group(rank, cfg.trainer.devices, url, cfg.trainer.accelerator):
        execute(cfg)


def launch(cfg):
    from src.engine.run import execute

    size = cfg.trainer.devices
    if size == 1:
        return execute(cfg)
    if size < 1 or cfg.trainer.get("num_nodes", 1) != 1 or cfg.trainer.accelerator == "mps":
        raise ValueError("Expected positive device count on a single CPU or CUDA node")
    if cfg.trainer.accelerator in ("gpu", "cuda") and size > torch.cuda.device_count():
        raise ValueError("Not enough CUDA devices")
    # Do not pass Hydra runtime resolvers or external logger credentials to workers.
    config = {
        key: OmegaConf.to_container(cfg[key], resolve=True)
        if OmegaConf.is_config(cfg[key])
        else cfg[key]
        for key in (
            "model",
            "data",
            "trainer",
            "callbacks",
            "paths",
            "train",
            "test",
            "seed",
            "ckpt_path",
        )
        if key in cfg
    }
    with TemporaryDirectory() as temp:
        url = (Path(temp) / "group").as_uri()
        ctx = torch.multiprocessing.get_context("spawn")
        workers = [ctx.Process(target=_worker, args=(r, url, config)) for r in range(1, size)]
        try:
            for p in workers:
                p.start()
            with process_group(0, size, url, cfg.trainer.accelerator):
                result = execute(cfg)
            for p in workers:
                p.join()
                if p.exitcode:
                    raise RuntimeError(f"DDP worker exited with {p.exitcode}")
            return result
        finally:
            for p in workers:
                if p.is_alive():
                    p.terminate()
                    p.join()
