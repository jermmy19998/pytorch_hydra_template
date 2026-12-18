"""Serialize and restore native training state at epoch boundaries."""

import hashlib
import json
import random
import shutil
from contextlib import contextmanager
from copy import copy, deepcopy
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from accelerate.utils import load
from grayai.callbacks import EMA, SWA

CHECKPOINT_EXTENSIONS = (".ckpt", ".pt", ".torchscript")


def evaluation_model(model, average):
    if isinstance(average, EMA):
        return average.finalize()
    if isinstance(average, SWA):
        return average.swa_model.module if average.swa_model is not None else model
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
    if training.swa:
        settings.update(resolved_fields(training, ("swa_lr", "swa_anneal_epochs")))
    else:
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
    signature = resume_signature(config)
    # timm's Plateau state omits the patience and cooldown counters.
    scheduler = components["scheduler"]
    components["scheduler"] = getattr(scheduler, "lr_scheduler", scheduler)
    signature.update(world_size=accelerator.num_processes, data_sha256=run["data_sha256"])
    components.update(monitor=config.metric.monitor, mode=config.metric.mode, signature=signature)
    start, step, best = 0, 0, None
    if config.ckpt_path:
        start, step, best = resume_checkpoint(
            config.ckpt_path,
            checkpoint=checkpoint if accelerator.is_main_process else None,
            strict=config.strict_resume,
            run=run,
            **components,
        )
    make_state = partial(
        checkpoint_state,
        run=run,
        format=checkpoint.format if checkpoint else None,
        averaging="ema_model" if config.training.ema else "swa_model",
        **components,
    )
    return start, step, best, make_state


def checkpoint_state(
    weights_only=False,
    streams=None,
    *,
    run=None,
    format,
    averaging,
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
    weights = {"model": selected}
    state = {"run": run, "weights": weights}
    if weights_only:
        return state
    components = {"optimizer": optimizer, "scheduler": scheduler, "scaler": scaler}
    if format == "ckpt":
        weights.update(components, model=model)
        if average is not None:
            weights[averaging] = average
    else:
        state.update({k: obj.state_dict() for k, obj in components.items() if obj is not None})
        if average is not None:
            state.update(raw_model=model.state_dict(), average=average.state_dict())
    state.update(
        epoch=epoch,
        global_step=global_step,
        signature=signature,
        best_score=best_score,
        monitor=monitor,
        mode=mode,
        data=data,
        early=early.state_dict() if early else None,
        **local_rng(device),
    )
    if streams:
        state["rank_rng"] = streams
    return state


def resume_file(path):
    return Path(str(path) + ".resume")


def weight_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_checkpoint(path, *, resume=False):
    if Path(path).suffix.lower() == ".torchscript":
        extra = {"training.pt": b""} if resume else {}
        module = torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
        state = {"state_dict": module.state_dict()}
        if extra.get("training.pt"):
            state.update(
                load(BytesIO(extra["training.pt"]), map_location="cpu", weights_only=True)
            )
    else:
        state = load(path, map_location="cpu", weights_only=True)
        if "model" in state and "best_epoch" in state:
            state["state_dict"] = state.pop("model")
            average = state.get("ema_model", state.get("swa_model"))
            if average is not None:
                state.update(raw_model=state["state_dict"], average=average)
                averaged_weights = average.get("model", average)
                if averaged_weights is not None and averaged_weights["n_averaged"].item():
                    state["state_dict"] = {
                        k.removeprefix("module."): v
                        for k, v in averaged_weights.items()
                        if k.startswith("module.")
                    }
        elif "state_dict" not in state:
            state = {"state_dict": state}
    if resume and resume_file(path).is_file():
        metadata = load(resume_file(path), map_location="cpu", weights_only=True)
        if metadata.pop("sha256") != weight_digest(path):
            raise ValueError("Resume metadata does not match checkpoint weights")
        if not metadata["validated"]:
            state["score"] = None
        state.update(metadata)
    return state


def load_weights(model, path):
    state = _load_checkpoint(path)
    model.load_state_dict(state["state_dict"])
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
    if "optimizer" not in state or "data" not in state:
        raise ValueError("Resume requires a full checkpoint and its matching .resume file")
    if (state.get("monitor", monitor), state.get("mode", mode)) != (monitor, mode):
        raise ValueError("Resume requires the same metric monitor and mode")
    if any(data[key] != state["data"][key] for key in ("fold", "fold_sha256")):
        raise ValueError("Checkpoint fold or manifest differs")
    if strict:
        if data != state["data"]:
            raise ValueError("Checkpoint input settings differ")
        previous = state["signature"]
        # Older timm checkpoints named the concrete scheduler instead of the preset.
        early = previous.get("early_stopping")
        if early and early.get("_target_") == "source.engine.callbacks.EarlyStopping":
            early["_target_"] = "grayai.callbacks.EarlyStopping"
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
    run=None,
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
    if scheduler and state.get("scheduler") is not None:
        swa_active = isinstance(average, SWA) and average.swa_model is not None
        if not swa_active and _extended_cosine(state.get("signature") or {}, signature or {}):
            if scheduler.t_in_epochs:
                scheduler.step(state["epoch"] + 1)
            else:
                scheduler.step_update(state["global_step"])
        else:
            scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    if early and state["early"]:
        saved = state["early"]
        if isinstance(saved, (tuple, list)):  # Pre-GrayAI checkpoints.
            best, wait = saved
            saved = dict(early.state_dict(), best_value=best, num_bad_steps=wait)
        early.load_state_dict(saved)
    if checkpoint and state.get("saver"):
        checkpoint.load_state_dict(state["saver"])
        if checkpoint.best_epoch is not None:
            previous = Path(path)
            if (
                state["epoch"] != checkpoint.best_epoch
                or state.get("score") != checkpoint.best_score
            ):
                previous = previous.with_name("best" + previous.suffix)
            if not previous.is_file():
                previous = Path(state["run"]["best_model_path"])
            best = checkpoint.directory / f"best.{checkpoint.format}"
            checkpoint.directory.mkdir(parents=True, exist_ok=True)
            if previous.resolve() != best.resolve():
                carry_best_checkpoint(previous, best, model, checkpoint)
                info = previous.with_name("best.json")
                if info.exists():
                    from source.utils.logging import write_report

                    report = json.loads(info.read_text(encoding="utf-8"))
                    if (
                        report["epoch"] == checkpoint.best_epoch
                        and report["score"] == checkpoint.best_score
                    ):
                        write_report(
                            best.with_suffix(".json"), {**report, "checkpoint": best.name}
                        )
                    else:
                        write_report(
                            best.with_suffix(".json"),
                            {
                                "checkpoint": best.name,
                                "epoch": checkpoint.best_epoch,
                                "score": checkpoint.best_score,
                            },
                        )
            run.update(
                best_model_path=str(best),
                best_score=checkpoint.best_score,
                best_epoch=checkpoint.best_epoch,
            )
    _restore_rng(state, device, signature)
    return state["epoch"] + 1, state["global_step"], state.get("best_score", state.get("best_acc"))


def link_checkpoint(source, dest):
    """Keep weights and their optional resume state together under each alias."""
    for src, dst in ((source, dest), (resume_file(source), resume_file(dest))):
        if not src.is_file():
            dst.unlink(missing_ok=True)
            continue
        with atomic_output(dst) as tmp:
            try:
                tmp.hardlink_to(src)
            except OSError:
                shutil.copyfile(src, tmp)


def carry_best_checkpoint(previous, best, model, saver):
    """Keep the original best for inference when resuming in a new directory."""
    if previous.suffix == best.suffix:
        link_checkpoint(previous, best)
        return
    selected = deepcopy(model)
    load_weights(selected, previous)
    with TemporaryDirectory(dir=best.parent) as temp:
        writer = copy(saver)
        writer.directory = Path(temp)
        paths = writer.save(selected, epoch=saver.best_epoch, score=saver.best_score)
        link_checkpoint(paths["last"], best)
