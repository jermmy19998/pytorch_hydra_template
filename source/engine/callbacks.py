"""Validation decisions and reporting for the native training loop."""

import logging
import math
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from string import Formatter
from tempfile import TemporaryDirectory

from accelerate.utils import gather_object, save
from grayai.callbacks import EarlyStopping, SaveCheckpoint

from configs import instantiate, resolved_fields
from source.engine.checkpoint import (
    atomic_output,
    link_checkpoint,
    local_rng,
    resume_file,
    weight_digest,
)
from source.utils.logging import record_metrics, write_report

log = logging.getLogger(__name__)


def direction(mode):
    return {"max": 1, "min": -1}[mode]


def build_early_stopping(config):
    if not config:
        return None
    # GrayAI stops after exceeding patience. The CLI counts the triggering check.
    options = resolved_fields(config, ["_target_", "mode", "min_delta", "patience"])
    if options["patience"] > 0:
        options["patience"] -= 1
    return instantiate(options)


@dataclass
class TrainingEvents:
    """Report one fold's metrics and make validation decisions."""

    monitor: str
    mode: str
    early: EarlyStopping | None
    early_options: object
    progress: object
    loggers: list
    check_finite: bool
    step: int = 0
    best: float | None = None
    metrics: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)
    epoch: int = 0
    stopped: bool = False
    validated: bool = False

    def begin(self, epoch, epochs, lr):
        self.epoch = epoch
        self.current.clear()
        self.validated = self.stopped = False
        if self.progress:
            self.progress.begin_epoch(epoch, epochs, lr)

    def record(self, stage, scores):
        if self.check_finite and not all(math.isfinite(v) for v in scores.values()):
            raise FloatingPointError(f"Non-finite {stage} metrics: {scores}")
        if stage == "val":
            key = self.monitor.removeprefix("val/")
            if key not in scores:
                raise ValueError(f"Missing validation metric {key!r}. Available: {list(scores)}")
            sign = direction(self.mode)
            if self.best is None or sign * scores[key] > sign * self.best:
                self.best = scores[key]
            scores = {**scores, f"{key}_best": self.best}
            self.validated = True
            # A second validation in this epoch may report different auxiliary scores.
            self.current = {k: v for k, v in self.current.items() if not k.startswith("val/")}
        self.current.update({f"{stage}/{k}": v for k, v in scores.items()})
        self.metrics.update(
            record_metrics(stage, scores, epoch=self.epoch, step=self.step, loggers=self.loggers)
        )
        if self.progress:
            self.progress.record(stage, scores)

    def on_validation(self, scores, *, mid_epoch):
        self.record("val", scores)
        options = self.early_options
        if not self.early or (mid_epoch and options.check_on_train_epoch_end):
            return False
        key = options.monitor
        if key not in self.current and not options.get("strict", True):
            return False
        value = float(self.current[key])
        sign = direction(self.early.mode)
        threshold = options.stopping_threshold
        divergence = options.get("divergence_threshold")
        self.stopped = (
            (options.get("check_finite", True) and not math.isfinite(value))
            or (threshold is not None and sign * (value - threshold) > 0)
            or (divergence is not None and sign * (value - divergence) < 0)
            or self.early.step(value)
        )
        if options.get("verbose") and self.early.num_bad_steps:
            log.info("%s: %d checks without improvement", key, self.early.num_bad_steps)
        return self.stopped


def build_checkpoint(config) -> SaveCheckpoint:
    for key in ("every_n_epochs", "keep_last_n"):
        if config.get(key) is not None and config[key] < 1:
            raise ValueError(f"{key} must be positive or null")
    return instantiate(
        resolved_fields(config, ("_target_", "mode")),
        directory=config.dirpath,
        format=config.extension.removeprefix("."),
    )


def save_training(checkpoint, options, events, make_state, accelerator, *, mid_epoch=False):
    weights_only = options.save_weights_only or mid_epoch
    streams = None
    if accelerator.use_distributed and not weights_only:
        streams = gather_object([local_rng(accelerator.device)])
    if not accelerator.is_main_process:
        return
    state = make_state(
        weights_only, streams, epoch=events.epoch, global_step=events.step, best_score=events.best
    )
    save_checkpoint(
        checkpoint,
        options,
        state,
        events.current,
        events.epoch,
        events.step,
        mid_epoch=mid_epoch,
    )


def save_checkpoint(saver, options, state, metrics, epoch, step, *, mid_epoch=False):
    """GrayAI selects the best model. Attach template resume data to epoch boundaries."""
    root, ext = saver.directory, "." + saver.format
    run = state["run"]
    score = metrics.get(options.monitor)
    top_k = options.save_top_k
    if mid_epoch and (not top_k or score is None):
        return
    if score is None and options.monitor.startswith("val/") and "val/loss" in metrics:
        raise ValueError(f"Missing checkpoint metric {options.monitor!r}")

    if mid_epoch:
        # GrayAI always writes last. Keep the last resumable epoch intact.
        writer = copy(saver)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            writer.directory = Path(tmp)
            paths = writer.save(**state["weights"], epoch=epoch, score=score)
            if "best" in paths:
                best = root / paths["best"].name
                link_checkpoint(paths["best"], best)
                paths["best"] = best
                saver.load_state_dict(writer.state_dict())
            if top_k != 1 or ("best" in paths and options.filename != "best"):
                save_ranked(paths["last"], options, run, metrics, epoch, step)
    else:
        # Skipped validations have no score and cannot set a best.
        previous = saver.state_dict()
        paths = saver.save(
            **state["weights"],
            epoch=epoch,
            score=score if score is not None else (saver.best_score or 0.0),
        )
        if score is None or not top_k:
            saver.load_state_dict(previous)
            if "best" in paths:
                paths.pop("best").unlink()
    if "best" in paths:
        run.update(
            best_model_path=str(paths["best"]), best_score=saver.best_score, best_epoch=epoch
        )
        write_report(
            root / "best.json",
            {
                "checkpoint": paths["best"].name,
                "epoch": epoch,
                "epoch_number": epoch + 1,
                "mid_epoch": mid_epoch,
                "global_step": step,
                "monitor": options.monitor,
                "score": score,
                "loss": metrics.get("val/loss"),
                "metrics": metrics,
            },
        )
    if mid_epoch:
        return
    last = paths["last"]
    if options.save_last:
        run["last_model_path"] = str(last)

    if not options.save_weights_only:
        state.pop("weights")
        state.update(
            sha256=weight_digest(last), validated=score is not None, saver=saver.state_dict()
        )
        with atomic_output(resume_file(last)) as tmp:
            save(state, tmp)
        if "best" in paths:
            with atomic_output(resume_file(paths["best"])) as tmp:
                tmp.hardlink_to(resume_file(last))
    else:
        for path in paths.values():
            resume_file(path).unlink(missing_ok=True)

    period = options.every_n_epochs
    if period and (epoch + 1) % period == 0:
        link_checkpoint(last, root / f"epoch_{epoch:03}{ext}")
        if options.keep_last_n:
            expired = epoch - period * options.keep_last_n
            if expired >= 0:
                old = root / f"epoch_{expired:03}{ext}"
                old.unlink(missing_ok=True)
                resume_file(old).unlink(missing_ok=True)

    if score is not None and (
        top_k not in (0, 1) or ("best" in paths and options.filename != "best")
    ):
        save_ranked(last, options, run, metrics, epoch, step)
    if not options.save_last:
        last.unlink()
        resume_file(last).unlink(missing_ok=True)


def save_ranked(last, options, run, metrics, epoch, step):
    """Keep additional named weights only when requested."""
    template = options.filename
    if template == "best":
        template = "ranked_{epoch:03}_{step}"
    parts = []
    for literal, key, spec, _ in Formatter().parse(template):
        parts.append(literal)
        if key is not None:
            if options.auto_insert_metric_name:
                parts.append(key.replace("/", "_") + "=")
            parts.append(format({"epoch": epoch, "step": step, **metrics}[key], spec))
    name = "".join(parts)
    if (
        not name
        or "/" in name
        or "\\" in name
        or name in (".", "..", "best", "last")
        or name.startswith("epoch_")
    ):
        raise ValueError("Expected a single filename distinct from checkpoint aliases")
    root = Path(options.dirpath)
    path = root / (name + last.suffix)
    ranked = run.setdefault("ranked", {})
    index = 0
    while path.exists():
        index += 1
        path = root / f"{name}_{index}{last.suffix}"
    ranked[str(path)] = float(metrics[options.monitor])
    if 0 < options.save_top_k < len(ranked):
        worst = min(reversed(ranked), key=lambda p: direction(options.mode) * ranked[p])
        ranked.pop(worst)
        if worst == str(path):
            return
        Path(worst).unlink()
        resume_file(worst).unlink(missing_ok=True)
    link_checkpoint(last, path)
