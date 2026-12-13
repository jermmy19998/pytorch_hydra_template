"""Independent fold processes, each restricted to one visible GPU."""

import logging
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import torch
from omegaconf import OmegaConf

from source.utils.builders import build_data
from source.utils.rich_utils import job_log_handler

assigned_gpu = None


def fold_devices(cfg, folds):
    if not folds or not cfg.train:
        raise ValueError("parallel=true requires training with fold=2, fold=0,3 or fold=all")
    if (
        cfg.trainer.get("strategy") == "ddp"
        or "LOCAL_RANK" in os.environ
        or torch.distributed.is_initialized()
    ):
        raise ValueError("parallel=true cannot be combined with DDP or torchrun")
    count = min(len(folds), torch.cuda.device_count())
    if not count:
        raise ValueError("parallel=true requires at least one visible CUDA GPU")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    return mask.split(",")[:count] if mask else [str(i) for i in range(count)]


def _bind_gpu(devices, log_path):
    global assigned_gpu
    assigned_gpu = devices.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = assigned_gpu
    handlers = [logging.StreamHandler()]
    if log_path:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.set_name("file")
        handlers.append(file_handler)
    logging.basicConfig(
        level=logging.INFO, format="[%(processName)s] %(message)s", handlers=handlers
    )


def _collect_fold(config):
    from source.train import train

    logging.getLogger(__name__).info(
        "Training fold %s on GPU %s", config["data"]["fold"], assigned_gpu
    )
    metrics, objects = train(OmegaConf.create(config))
    size = (
        len(objects["datamodule"].data_val.dataset)
        if any(k.startswith("oof/") for k in metrics)
        else None
    )
    return metrics, objects["best_model_path"], size


def parallel_folds(jobs, devices):
    """Prepare shared data once and return only CPU metrics and paths, in request order."""
    build_data(jobs[0].data).prepare_data()
    context = mp.get_context("spawn")
    slots = context.SimpleQueue()
    for device in devices:
        slots.put(device)
    configs = []
    for job in jobs:
        # Resolve Hydra paths in the parent, after assigning each fold its own directory.
        job = OmegaConf.masked_copy(job, [key for key in job if key != "hydra"])
        configs.append(OmegaConf.to_container(job, resolve=True))
    handler = job_log_handler()
    log_path = handler.baseFilename if handler else None
    with ProcessPoolExecutor(
        max_workers=len(devices),
        mp_context=context,
        initializer=_bind_gpu,
        initargs=(slots, log_path),
    ) as pool:
        return list(pool.map(_collect_fold, configs))
