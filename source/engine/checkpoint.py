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


def checkpoint_state(
    weights_only=False,
    *,
    run=None,
    rank_rng=None,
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
        "state_dict": model.state_dict(),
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
    path, *, model, optimizer, scheduler, scaler, data, early, checkpoint, device, monitor, mode
):
    state = load_weights(model, path)
    if "optimizer" not in state:
        raise ValueError("Resume requires a full native checkpoint, not weights alone")
    if (state.get("monitor", "val/acc"), state.get("mode", "max")) != (monitor, mode):
        raise ValueError("Resume requires the same metric monitor and mode")
    optimizer.load_state_dict(state["optimizer"])
    if scheduler and state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    data.load_state_dict(state["data"])
    if early and state["early"]:
        early.best, early.wait = state["early"]
    if checkpoint and state["checkpoint"]:
        scores, best = state["checkpoint"]
        checkpoint.scores = {p: v for p, v in scores.items() if Path(p).is_file()}
        checkpoint.best_model_path = best if best in checkpoint.scores else ""
    streams = state.get("rank_rng", [state])
    rank = dist.get_rank() if dist.is_initialized() else 0
    stream = streams[rank % len(streams)]
    torch.set_rng_state(stream["rng"])
    random.setstate(stream["python_rng"])
    np.random.set_state(stream["numpy_rng"])
    if device.type == "cuda" and stream["cuda_rng"] is not None:
        torch.cuda.set_rng_state(stream["cuda_rng"], device)
    return state["epoch"] + 1, state["global_step"], state.get("best_score", state.get("best_acc"))
