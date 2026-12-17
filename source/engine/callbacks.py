"""Validation decisions and reporting for the native training loop."""

import json
import logging
import math
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from source.engine.checkpoint import (
    CHECKPOINT_EXTENSIONS,
    carry_best_checkpoint,
    link_checkpoint,
    local_rng,
    save_checkpoints,
)
from source.utils.logging import record_metrics, write_report

log = logging.getLogger(__name__)


def direction(mode):
    return {"max": 1, "min": -1}[mode]


@dataclass
class EarlyStopping:
    monitor: str
    mode: str = "min"
    patience: int = 3
    min_delta: float = 0.0
    strict: bool = True
    check_finite: bool = True
    stopping_threshold: float | None = None
    divergence_threshold: float | None = None
    check_on_train_epoch_end: bool | None = None
    verbose: bool = False
    best: float | None = field(default=None, init=False)
    wait: int = field(default=0, init=False)

    def check(self, metrics):
        if not self.strict and self.monitor not in metrics:
            return False
        value = float(metrics[self.monitor])
        sign = direction(self.mode)
        if self.check_finite and not math.isfinite(value):
            return True
        if self.stopping_threshold is not None and sign * (value - self.stopping_threshold) > 0:
            return True
        if (
            self.divergence_threshold is not None
            and sign * (value - self.divergence_threshold) < 0
        ):
            return True
        if self.best is None or sign * (value - self.best) > abs(self.min_delta):
            self.best, self.wait = value, 0
            return False
        self.wait += 1
        if self.verbose:
            log.info("%s: %d checks without improvement", self.monitor, self.wait)
        return self.wait >= self.patience


@dataclass
class ModelCheckpoint:
    dirpath: str | None = None
    filename: str | None = None
    extension: str = "ckpt"
    monitor: str | None = None
    mode: str = "min"
    save_last: bool | None = None
    save_top_k: int = 1
    save_weights_only: bool = False
    every_n_epochs: int | None = None
    keep_last_n: int | None = None
    archives: list = field(default_factory=list, init=False)
    improvements: int = field(default=0, init=False)
    auto_insert_metric_name: bool = True
    verbose: bool = False
    best_model_path: str = field(default="", init=False)
    scores: dict = field(default_factory=dict, init=False)

    owned: set = field(default_factory=set, init=False)

    def __post_init__(self):
        self.extension = "." + str(self.extension).removeprefix(".").lower()
        if self.extension not in CHECKPOINT_EXTENSIONS:
            raise ValueError(f"Unknown checkpoint extension. Choose from {CHECKPOINT_EXTENSIONS}")
        for n in (self.every_n_epochs, self.keep_last_n):
            if n is not None and (type(n) is not int or n < 1):
                raise ValueError("every_n_epochs and keep_last_n must be positive integers")
        if self.keep_last_n and not self.every_n_epochs:
            self.every_n_epochs = 1
        if type(self.save_top_k) is not int or self.save_top_k < -1:
            raise ValueError("save_top_k must be -1, 0 or a positive integer")

    def save(
        self,
        *,
        epoch,
        step,
        metrics,
        make_state,
        default_root_dir=".",
        validated=True,
        mid_epoch=False,
    ):
        folder = Path(self.dirpath or Path(default_root_dir) / "checkpoints").resolve()
        folder.mkdir(parents=True, exist_ok=True)
        values = {k: float(v) for k, v in metrics.items()}
        periodic = not mid_epoch and self.every_n_epochs and (epoch + 1) % self.every_n_epochs == 0
        archive = folder / f"epoch_{epoch:03d}{self.extension}" if periodic else None
        last = folder / f"last{self.extension}" if self.save_last and not mid_epoch else None
        best = folder / f"best{self.extension}"
        target = removed = None
        improved = False
        if self.save_top_k and (validated if self.monitor else not mid_epoch):
            target, removed, improved = self._rank(folder, epoch, step, values)
        if not (target or last or archive):
            return
        state = make_state(self.save_weights_only or mid_epoch)
        if improved:
            self.improvements += 1
            self.best_model_path = str(best)
        else:
            self._carry_best(best, state.get("scripted"))
        if mid_epoch:
            state["mid_epoch"] = True
        expired = self._track_archive(archive)
        if not self.save_weights_only and not mid_epoch:
            state["archives"] = self.archives
            state["checkpoint"] = (self.scores, self.best_model_path)
        save_checkpoints(state, (target, archive, last), self.owned, self.verbose)
        if improved:
            if target != best:
                link_checkpoint(target, best)
            self._write_best(best, state.get("run") or {}, values, epoch, step, mid_epoch)
        if state.get("run"):
            self._write_report(state["run"], folder, improved)
        self._discard(expired, folder)
        self._discard(removed, folder)

    def _rank(self, folder, epoch, step, values):
        score = direction(self.mode) * values[self.monitor] if self.monitor else epoch
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite checkpoint score: {self.monitor}")
        if 0 < self.save_top_k <= len(self.scores) and score <= min(self.scores.values()):
            return None, None, False
        path = self._ranked_path(folder, epoch, step, values)
        if path.stem == "last" or (
            self.every_n_epochs and path.stem.startswith("epoch_") and path.stem[6:].isdecimal()
        ):
            raise ValueError("Checkpoint filename conflicts with last or periodic archive")
        if self.save_top_k != 1 and str(path) in self.scores:
            stem = f"{path.stem}_step_{step}"
            path = folder / f"{stem}{self.extension}"
            suffix = 1
            while str(path) in self.scores:
                path = folder / f"{stem}_{suffix}{self.extension}"
                suffix += 1
        improved = not self.scores or score > max(self.scores.values())
        self.scores[str(path)] = score
        removed = None
        if 0 < self.save_top_k < len(self.scores):
            removed = min(self.scores, key=self.scores.get)
            del self.scores[removed]
        return path, removed, improved

    def _discard(self, path, folder):
        if path not in self.owned:
            return
        file = Path(path)
        if file.resolve().parent == folder and file.suffix == self.extension:
            file.unlink(missing_ok=True)
            self.owned.discard(path)

    def _track_archive(self, archive):
        if archive:
            self.archives.append(str(archive))
        if self.keep_last_n and len(self.archives) > self.keep_last_n:
            return self.archives.pop(0)
        return None

    def _carry_best(self, best, scripted):
        """Keep a resumed run self-contained if no new checkpoint wins."""
        previous = Path(self.best_model_path) if self.best_model_path else None
        if previous and previous != best:
            carry_best_checkpoint(previous, best, scripted)
            report = previous.with_suffix(".json")
            if report.is_file():
                info = json.loads(report.read_text(encoding="utf-8"))
                info["checkpoint"] = best.name
                write_report(best.with_suffix(".json"), info)
            if self.best_model_path in self.scores:
                self.scores[str(best)] = self.scores.pop(self.best_model_path)
            self.best_model_path = str(best)

    def _write_best(self, best, run, values, epoch, step, mid_epoch):
        current = {key: value if math.isfinite(value) else None for key, value in values.items()}
        write_report(
            best.with_suffix(".json"),
            {
                "checkpoint": best.name,
                "run_name": run.get("run_name"),
                "fold": run.get("fold"),
                "epoch": epoch,
                "epoch_number": epoch + 1,
                "global_step": step,
                "mid_epoch": mid_epoch,
                "monitor": self.monitor,
                "mode": self.mode,
                "score": current.get(self.monitor),
                **({"loss": current["val/loss"]} if "val/loss" in current else {}),
                "metrics": current,
            },
        )

    def save_training(self, events, make_state, accelerator, *, mid_epoch=False):
        streams = None
        if accelerator.use_distributed:
            if not mid_epoch and not self.save_weights_only:
                from accelerate.utils import gather_object

                streams = gather_object([local_rng(accelerator.device)])
            if not accelerator.is_main_process:
                return
        self.save(
            epoch=events.epoch,
            step=events.step,
            metrics=events.current,
            validated=events.validated,
            mid_epoch=mid_epoch,
            make_state=partial(
                make_state,
                streams=streams,
                epoch=events.epoch,
                global_step=events.step,
                best_score=events.best,
            ),
        )

    def restore(self, path, state):
        scores, best = state["checkpoint"]

        def relocated(p):
            candidate = Path(path).resolve().parent / Path(p).name
            return str(candidate) if candidate.is_file() else p

        self.scores = {}
        for original, score in scores.items():
            current = relocated(original)
            if Path(current).is_file():
                self.scores[current] = score
        current = relocated(best) if best else None
        self.best_model_path = (
            current if self.save_top_k and current and Path(current).is_file() else ""
        )
        if not self.best_model_path:
            self.scores.clear()
        elif scores and max(self.scores.values(), default=None) != max(scores.values()):
            # The canonical best may have been copied without its ranked alias.
            self.scores[self.best_model_path] = max(scores.values())
        archives = map(relocated, state.get("archives", []))
        self.archives = [p for p in archives if Path(p).is_file()]

    def inference_path(self):
        if self.best_model_path:
            return self.best_model_path
        if self.save_last:
            last = Path(self.dirpath) / f"last{self.extension}"
            if last.is_file():
                return str(last.resolve())
        return None

    def _ranked_path(self, folder, epoch, step, values):
        template = self.filename or "best"
        if template == "best" and self.save_top_k != 1:
            template = "ranked_{epoch:03d}_{step}"
        if self.auto_insert_metric_name:
            for key in ("epoch", "step", *values):
                label = key.replace("/", "_")
                template = template.replace("{" + key + ":", label + "={" + key + ":").replace(
                    "{" + key + "}", label + "={" + key + "}"
                )
        name = template.format(epoch=epoch, step=step, **values) + self.extension
        if Path(name).name != name or "\\" in name:
            raise ValueError("Checkpoint filename must be a single filename")
        return folder / name

    def _write_report(self, run, folder, improved):
        best = self.best_model_path
        last = folder / f"last{self.extension}"
        summary = {
            **run,
            "monitor": self.monitor,
            "mode": self.mode,
            "best_score": max(self.scores.values()) * direction(self.mode)
            if best and self.monitor
            else None,
            "best_model_path": best or None,
            "last_model_path": str(last) if self.save_last and last.exists() else None,
        }
        report = Path(summary["output_dir"]) / "run.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        write_report(report, summary)
        if improved:
            log.info(
                "Best checkpoint: %s (%s=%s)",
                best,
                self.monitor,
                summary["best_score"],
                extra={"epoch_detail": True},
            )


@dataclass
class TrainingEvents:
    """Report one fold's metrics and make validation decisions."""

    monitor: str
    mode: str
    early: object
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
        early = self.early
        if early and not (mid_epoch and early.check_on_train_epoch_end):
            self.stopped = early.check(self.current)
        return self.stopped
