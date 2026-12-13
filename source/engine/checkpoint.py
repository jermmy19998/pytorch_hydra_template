"""Serialize and restore native training state at epoch boundaries."""

import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def _local_rng(device):
    rng = np.random.get_state()
    return {
        "rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": (rng[0], rng[1].tolist(), *rng[2:]),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def collect_rng(device):
    """Collect one RNG stream per process, not just the writer's stream."""
    local = _local_rng(device)
    if not dist.is_initialized():
        return [local]
    states = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(local, states, dst=0)
    return states


def resume_signature(cfg, world_size):
    """Compare update semantics before restoring optimizer or random streams."""
    from omegaconf import OmegaConf

    keys = (
        "task",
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
    settings = {
        key: OmegaConf.to_container(cfg[key], resolve=True)
        if OmegaConf.is_config(cfg[key])
        else cfg[key]
        for key in keys
        if key in cfg
    }
    settings["world_size"] = world_size
    settings["data"] = {k: cfg.data.get(k) for k in ("batch_size", "seed")}
    settings["transforms"] = OmegaConf.to_container(cfg.data.transforms, resolve=True)
    settings["trainer"] = {
        k: cfg.trainer.get(k)
        for k in (
            "precision",
            "accumulate_grad_batches",
            "gradient_clip_val",
            "limit_train_batches",
            "sync_batchnorm",
            "check_val_every_n_epoch",
            "val_check_interval",
            "limit_val_batches",
            "overfit_batches",
        )
    }
    return settings


def checkpoint_state(
    weights_only=False,
    *,
    run=None,
    rank_rng=None,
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
        "state_dict": (
            average.module if average is not None and average.n_averaged.item() else model
        ).state_dict(),
        "epoch": epoch,
        "global_step": global_step,
    }
    if run is not None:
        state["run"] = run
    if weights_only:
        return state
    if rank_rng is None:
        rank_rng = [_local_rng(device)]
    state.update(
        signature=signature,
        raw_model=model.state_dict() if average is not None else None,
        average=average.state_dict() if average is not None else None,
        plateau=scheduler.lr_scheduler.state_dict()
        if hasattr(scheduler, "lr_scheduler")
        else None,
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler else None,
        scaler=scaler.state_dict(),
        best_score=best_score,
        monitor=monitor,
        mode=mode,
        data=data.state_dict(),
        checkpoint=None,
        early=(early.best, early.wait) if early else None,
        rank_rng=rank_rng,
        **rank_rng[0],
    )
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
    state = load_weights(model, path)
    if "optimizer" not in state:
        raise ValueError("Resume requires a full native checkpoint, not weights alone")
    if (state.get("monitor", "val/acc"), state.get("mode", "max")) != (monitor, mode):
        raise ValueError("Resume requires the same metric monitor and mode")
    if strict:
        previous = state.get("signature")
        legacy = previous is not None and previous.get("data", {}).get("_target_") in {
            "source.dataset.dataset.MNISTDataModule",
            "source.dataset.mnist_datamodule.MNISTDataModule",
        }
        if (
            previous
            and "data" in previous
            and (legacy or previous["data"].get("_target_") is None)
        ):
            previous["data"].pop("_target_", None)
        if previous is not None and "transforms" not in previous:
            previous["transforms"] = {
                "mean": [0.1307],
                "std": [0.3081],
                "horizontal_flip": 0.0,
                "vertical_flip": 0.0,
                "rgb_mean": None,
                "rgb_std": None,
            }
        if previous is not None and previous != signature:
            changed = [key for key in previous if previous[key] != signature.get(key)]
            raise ValueError(f"Resume settings differ: {changed}")
        if len(state.get("rank_rng", [state])) != (
            dist.get_world_size() if dist.is_initialized() else 1
        ):
            raise ValueError("Resume world size differs")
        digest = state.get("run", {}).get("data_sha256")
        if digest and (
            not hasattr(data, "fingerprint")
            or (data.fingerprint(legacy=True) if legacy else data.fingerprint()) != digest
        ):
            raise ValueError("Resume dataset fingerprint differs")
    if state.get("raw_model") is not None:
        model.load_state_dict(state["raw_model"])
    if average is not None:
        if state.get("average") is None:
            raise ValueError("Checkpoint has no matching averaged model")
        average.load_state_dict(state["average"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler and state["scheduler"] is not None:
        if hasattr(scheduler, "t_initial") and "t_initial" not in state["scheduler"]:
            raise ValueError(
                "Legacy cosine state cannot be resumed with timm; use the original snapshot"
            )
        scheduler.load_state_dict(state["scheduler"])
        if hasattr(scheduler, "lr_scheduler"):
            inner = state.get("plateau") or state["scheduler"]
            if "num_bad_epochs" in inner:
                scheduler.lr_scheduler.load_state_dict(inner)
    scaler.load_state_dict(state["scaler"])
    if data.state_dict() != state["data"]:
        raise ValueError(
            "Checkpoint fold settings differ. Use the original fold.csv and input settings; replay pre-CSV runs with their archived code."
        )
    if early and state["early"]:
        early.best, early.wait = state["early"]
    if checkpoint and state["checkpoint"]:
        scores, best = state["checkpoint"]

        def relocated(p):
            candidate = Path(path).resolve().parent / Path(p).name
            return str(candidate) if candidate.is_file() else p

        checkpoint.scores = {
            relocated(p): v for p, v in scores.items() if Path(relocated(p)).is_file()
        }
        checkpoint.best_model_path = (
            relocated(best)
            if best and checkpoint.save_top_k and Path(relocated(best)).is_file()
            else ""
        )
        if not checkpoint.best_model_path:
            checkpoint.scores.clear()
        elif scores and max(checkpoint.scores.values(), default=None) != max(scores.values()):
            # The canonical best may have been copied without its ranked alias.
            checkpoint.scores[checkpoint.best_model_path] = max(scores.values())
        checkpoint.archives = [
            relocated(p) for p in state.get("archives", []) if Path(relocated(p)).is_file()
        ]
    streams = state.get("rank_rng", [state])
    rank = dist.get_rank() if dist.is_initialized() else 0
    stream = streams[rank % len(streams)]
    torch.set_rng_state(stream["rng"])
    random.setstate(stream["python_rng"])
    np.random.set_state(stream["numpy_rng"])
    if device.type == "cuda" and stream["cuda_rng"] is not None:
        torch.cuda.set_rng_state(stream["cuda_rng"], device)
    return state["epoch"] + 1, state["global_step"], state.get("best_score", state.get("best_acc"))
