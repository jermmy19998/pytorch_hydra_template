"""Serialize and restore native training state at epoch boundaries."""

import random
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def evaluation_model(model, average):
    if average is not None and average.n_averaged.item():
        return average.module
    return model


@contextmanager
def atomic_output(path):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / path.name
        yield output
        output.replace(path)


def local_rng(device):
    rng = np.random.get_state()
    return {
        "rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": (rng[0], rng[1].tolist(), *rng[2:]),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def resume_signature(cfg):
    """Compare update semantics before restoring optimizer or random streams."""
    from omegaconf import OmegaConf

    from configs import resolved_fields

    keys = (
        "aggregation",
        "top_k",
        "seed",
        "ema",
        "ema_decay",
        "swa",
        "swa_start",
        "model",
        "optimizer",
        "loss",
        "scheduler",
        "metric",
    )
    settings = resolved_fields(cfg, keys)
    if not cfg.ema:
        settings.pop("ema_decay", None)
    if not cfg.swa:
        settings.pop("swa_start", None)
    if cfg.aggregation != "topk_mean":
        settings.pop("top_k", None)
    settings["data"] = resolved_fields(cfg.data, ("batch_size", "dataset"))
    transforms = OmegaConf.to_container(cfg.data.transforms, resolve=True)
    if cfg.data.input_type != "rgb":
        transforms.pop("rgb", None)
    if cfg.data.input_type in ("rgb", "3d"):
        transforms.pop("grayscale", None)
    settings["transforms"] = transforms
    settings["trainer"] = {
        k: cfg.trainer.get(k)
        for k in (
            "precision",
            "accumulate_grad_batches",
            "gradient_clip_val",
            "limit_train_batches",
            "check_val_every_n_epoch",
            "val_check_interval",
            "limit_val_batches",
            "overfit_batches",
        )
    }
    return settings


def prepare_checkpoint(cfg, checkpoint, run, components, *, world_size):
    """Bind the same set of components for restoring and saving epoch state."""
    if not checkpoint and not cfg.ckpt_path:
        return 0, 0, None, None
    if checkpoint:
        checkpoint.objective = f"val/{cfg.objective}" if cfg.objective else None
        if not checkpoint.dirpath:
            checkpoint.dirpath = Path(cfg.trainer.default_root_dir) / "checkpoints"
    signature = resume_signature(cfg)
    signature.update(world_size=world_size, data_sha256=run["data_sha256"])
    components = {
        **components,
        "monitor": cfg.metric.monitor,
        "mode": cfg.metric.mode,
        "signature": signature,
    }
    start, step, best = 0, 0, None
    if cfg.ckpt_path:
        start, step, best = resume_checkpoint(
            cfg.ckpt_path, checkpoint=checkpoint, strict=cfg.strict_resume, **components
        )
    return start, step, best, partial(checkpoint_state, run=run, **components)


def checkpoint_state(
    weights_only=False,
    streams=None,
    *,
    run=None,
    average=None,
    signature=None,
    model,
    epoch,
    global_step,
    optimizer,
    scheduler,
    scaler,
    best_score,
    monitor,
    mode,
    data,
    early,
    device,
):
    state = {
        "state_dict": evaluation_model(model, average).state_dict(),
        "epoch": epoch,
        "global_step": global_step,
    }
    if run is not None:
        state["run"] = run
    if weights_only:
        return state
    state.update(
        signature=signature,
        raw_model=model.state_dict() if average is not None else None,
        average=average.state_dict() if average is not None else None,
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler else None,
        scaler=scaler.state_dict(),
        best_score=best_score,
        monitor=monitor,
        mode=mode,
        data=data,
        checkpoint=None,
        early=(early.best, early.wait) if early else None,
        **local_rng(device),
    )
    if streams:
        state["rank_rng"] = streams
    return state


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state))
    return state


def resume_checkpoint(
    path,
    *,
    model,
    optimizer,
    scheduler,
    scaler,
    data,
    early,
    checkpoint,
    device,
    monitor,
    mode,
    average=None,
    signature=None,
    strict=True,
):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "optimizer" not in state:
        raise ValueError("Resume requires a full native checkpoint, not weights alone")
    if (state.get("monitor", monitor), state.get("mode", mode)) != (monitor, mode):
        raise ValueError("Resume requires the same metric monitor and mode")
    if any(data[key] != state["data"][key] for key in ("fold", "fold_sha256")):
        raise ValueError("Checkpoint fold or manifest differs")
    if strict:
        if data != state["data"]:
            raise ValueError("Checkpoint input settings differ")
        previous = state["signature"]
        if previous != signature:
            changed = [
                key
                for key in previous.keys() | signature.keys()
                if previous.get(key) != signature.get(key)
            ]
            raise ValueError(f"Resume settings differ: {changed}")
    model.load_state_dict(
        state["raw_model"] if state.get("raw_model") is not None else state["state_dict"]
    )
    if average is not None:
        if state.get("average") is None:
            raise ValueError("Checkpoint has no matching averaged model")
        average.load_state_dict(state["average"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler and state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    if early and state["early"]:
        early.best, early.wait = state["early"]
    if checkpoint and state["checkpoint"]:
        checkpoint.restore(path, state)
    if "rank_rng" in state and signature and signature.get("world_size", 1) > 1:
        from accelerate import PartialState

        state.update(state["rank_rng"][PartialState().process_index])
    torch.set_rng_state(state["rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return state["epoch"] + 1, state["global_step"], state.get("best_score", state.get("best_acc"))
