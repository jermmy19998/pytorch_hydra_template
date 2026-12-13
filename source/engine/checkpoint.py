"""Serialize and restore native training state at epoch boundaries."""

import random
from pathlib import Path

import numpy as np
import torch


def checkpoint_state(
    weights_only=False,
    *,
    model,
    epoch,
    global_step,
    optimizer,
    scheduler,
    scaler,
    best_acc,
    data,
    early,
    device,
):
    state = {
        "state_dict": model.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
    }
    if weights_only:
        return state
    rng = np.random.get_state()
    state.update(
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler else None,
        scaler=scaler.state_dict(),
        best_acc=best_acc,
        data=data.state_dict(),
        checkpoint=None,
        early=(early.best, early.wait) if early else None,
        rng=torch.get_rng_state(),
        python_rng=random.getstate(),
        numpy_rng=(rng[0], rng[1].tolist(), *rng[2:]),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )
    return state


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state))
    return state


def resume_checkpoint(
    path, *, model, optimizer, scheduler, scaler, data, early, checkpoint, device
):
    state = load_weights(model, path)
    if "optimizer" not in state:
        raise ValueError("Resume requires a full native checkpoint, not weights alone")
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
    torch.set_rng_state(state["rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return state["epoch"] + 1, state["global_step"], state["best_acc"]
