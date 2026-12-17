"""Serialize and restore native training state at epoch boundaries."""

import logging
import random
import shutil
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from accelerate.utils import load, save
from grayai.callbacks import EMA

CHECKPOINT_EXTENSIONS = (".ckpt", ".pt", ".torchscript")


def evaluation_model(model, average):
    if isinstance(average, EMA):
        return average.finalize()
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


def resume_signature(config):
    """Compare update semantics before restoring optimizer or random streams."""
    from configs import resolved_fields

    keys = (
        "aggregation",
        "top_k",
        "model",
        "optimizer",
        "loss",
        "scheduler",
        "metric",
    )
    settings = resolved_fields(config, keys)
    training = config.training
    settings.update(resolved_fields(training, ("seed", "ema", "ema_decay", "swa", "swa_start")))
    if not training.ema:
        settings.pop("ema_decay", None)
    if not training.swa:
        settings.pop("swa_start", None)
    if config.aggregation != "topk_mean":
        settings.pop("top_k", None)
    settings["data"] = resolved_fields(
        config.data, ("batch_size", "dataset", "loader", "num_workers")
    )
    scheduler = settings.get("scheduler") or {}
    if scheduler.get("sched") == "cosine":
        settings["epochs"] = training.epochs
    callbacks = config.get("callbacks") or {}
    if callbacks.get("early_stopping"):
        settings["early_stopping"] = resolved_fields(callbacks, ["early_stopping"])[
            "early_stopping"
        ]
    settings["transforms"] = resolved_fields(config.data.transforms, ("train", "valid"))
    settings["trainer"] = {
        k: config.trainer.get(k)
        for k in (
            "precision",
            "deterministic",
            "benchmark",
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


def prepare_checkpoint(config, checkpoint, run, *, accelerator, **components):
    """Bind the same set of components for restoring and saving epoch state."""
    if not checkpoint and not config.ckpt_path:
        return 0, 0, None, None
    if checkpoint and not checkpoint.dirpath:
        checkpoint.dirpath = Path(config.paths.output_dir) / "checkpoints"
    signature = resume_signature(config)
    # timm's Plateau state omits the patience and cooldown counters.
    scheduler = components["scheduler"]
    components["scheduler"] = getattr(scheduler, "lr_scheduler", scheduler)
    signature.update(world_size=accelerator.num_processes, data_sha256=run["data_sha256"])
    components.update(monitor=config.metric.monitor, mode=config.metric.mode, signature=signature)
    start, step, best = 0, 0, None
    if config.ckpt_path:
        start, step, best = resume_checkpoint(
            config.ckpt_path, checkpoint=checkpoint, strict=config.strict_resume, **components
        )
    scripted = checkpoint is not None and checkpoint.extension == ".torchscript"
    make_state = partial(
        checkpoint_state,
        run=run,
        scripted=scripted,
        get_weights=accelerator.get_state_dict,
        **components,
    )
    return start, step, best, make_state


def checkpoint_state(
    weights_only=False,
    streams=None,
    *,
    run=None,
    scripted=False,
    get_weights,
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
    selected = evaluation_model(model, average)
    state = {"epoch": epoch, "global_step": global_step}
    if scripted:
        state["scripted"] = torch.jit.script(selected).eval()
    else:
        state["state_dict"] = get_weights(selected)
    if run is not None:
        state["run"] = run
    if weights_only:
        return state
    state.update(
        signature=signature,
        raw_model=get_weights(model) if average is not None else None,
        average=average.state_dict() if average is not None else None,
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler else None,
        scaler=scaler.state_dict() if scaler is not None else {},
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


def _load_checkpoint(path, *, resume=False):
    if Path(path).suffix.lower() != ".torchscript":
        return load(path, map_location="cpu", weights_only=True)
    extra = {"training.pt": b""} if resume else {}
    module = torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
    state = {}
    if extra.get("training.pt"):
        state = load(BytesIO(extra["training.pt"]), map_location="cpu", weights_only=True)
    state["state_dict"] = module.state_dict()
    return state


def load_weights(model, path):
    state = _load_checkpoint(path)
    model.load_state_dict(state.get("state_dict", state))
    return state


@contextmanager
def prediction_weights(model, path, *, restore):
    """Only back up the training weights if the caller will reuse this model."""
    if not path:
        yield model
        return
    if not restore:
        load_weights(model, path)
        yield model
        return
    original = model.state_dict()
    for key, value in original.items():
        original[key] = value.to("cpu", copy=True) if torch.is_tensor(value) else deepcopy(value)
    training = model.training
    try:
        load_weights(model, path)
        yield model
    finally:
        model.load_state_dict(original)
        model.train(training)


def _extended_cosine(previous, current):
    old, new = previous.get("epochs"), current.get("epochs")
    return (
        old is not None
        and new is not None
        and old < new
        and previous["scheduler"]["T_max"] == old
        and current["scheduler"]["T_max"] == new
    )


def _check_resume(state, data, monitor, mode, signature, strict):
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
        # Older timm checkpoints named the concrete scheduler instead of the preset.
        schedule = previous.get("scheduler") or {}
        preset = {
            "timm.scheduler.CosineLRScheduler": "cosine",
            "timm.scheduler.PlateauLRScheduler": "plateau",
        }.get(schedule.get("_target_"))
        if preset:
            schedule = {
                **schedule,
                "_target_": "timm.scheduler.create_scheduler_v2",
                "sched": preset,
            }
            previous = {**previous, "scheduler": schedule}
        if _extended_cosine(previous, signature):
            previous = {
                **previous,
                "scheduler": {**previous["scheduler"], "T_max": signature["epochs"]},
            }
        previous = {k: v for k, v in previous.items() if k != "epochs"}
        signature = {k: v for k, v in signature.items() if k != "epochs"}
        if previous != signature:
            changed = [
                key
                for key in previous.keys() | signature.keys()
                if previous.get(key) != signature.get(key)
            ]
            raise ValueError(f"Resume settings differ: {changed}")


def _restore_rng(state, device, signature):
    if "rank_rng" in state and signature and signature.get("world_size", 1) > 1:
        from accelerate import PartialState

        rank = PartialState().process_index
        if rank < len(state["rank_rng"]):
            state = state["rank_rng"][rank]
    torch.set_rng_state(state["rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)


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
    state = _load_checkpoint(path, resume=True)
    _check_resume(state, data, monitor, mode, signature, strict)
    if average is not None and state.get("average") is None:
        raise ValueError("Checkpoint has no matching averaged model")
    model.load_state_dict(
        state["raw_model"] if state.get("raw_model") is not None else state["state_dict"]
    )
    if average is not None:
        average.load_state_dict(state["average"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler and state["scheduler"] is not None:
        if _extended_cosine(state.get("signature") or {}, signature or {}):
            if scheduler.t_in_epochs:
                scheduler.step(state["epoch"] + 1)
            else:
                scheduler.step_update(state["global_step"])
        else:
            scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state["scaler"]:
        scaler.load_state_dict(state["scaler"])
    if early and state["early"]:
        early.best, early.wait = state["early"]
    if checkpoint and state["checkpoint"]:
        checkpoint.restore(path, state)
    _restore_rng(state, device, signature)
    return state["epoch"] + 1, state["global_step"], state.get("best_score", state.get("best_acc"))


def link_checkpoint(source, dest):
    with atomic_output(dest) as tmp:
        try:
            tmp.hardlink_to(source)
        except OSError:
            shutil.copyfile(source, tmp)


def carry_best_checkpoint(previous, best, scripted):
    """Re-encode a previous winner only when the resumed run switches serialization."""
    if (previous.suffix == ".torchscript") == (best.suffix == ".torchscript"):
        link_checkpoint(previous, best)
        return
    state = _load_checkpoint(previous, resume=True)
    if best.suffix == ".torchscript":
        state["scripted"] = deepcopy(scripted)
        state["scripted"].load_state_dict(state.pop("state_dict"))
    save_checkpoints(state, [best], set(), False)


def save_checkpoints(state, destinations, owned, verbose):
    """Serialize once and link the other names to the same checkpoint."""
    saved = None
    for dest in filter(None, destinations):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if saved is None:
            with atomic_output(dest) as tmp:
                if dest.suffix == ".torchscript":
                    module = state.pop("scripted")
                    extra = {}
                    if "optimizer" in state:
                        buffer = BytesIO()
                        save(state, buffer)
                        extra["training.pt"] = buffer.getvalue()
                    torch.jit.save(module, str(tmp), _extra_files=extra)
                else:
                    save(state, tmp)
            saved = dest
        else:
            link_checkpoint(saved, dest)
        owned.add(str(dest))
        if verbose:
            logging.getLogger(__name__).info("Saved %s", dest)
