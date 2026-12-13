"""Validation decisions and rank-zero reporting for the native training loop."""

import json
import logging
import math
import shutil
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text

from source.utils.rich_utils import print_report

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


def _link_checkpoint(source, dest):
    """Publish an independent name without serializing the same state twice."""
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        tmp.hardlink_to(source)
    except OSError:
        shutil.copyfile(source, tmp)
    tmp.replace(dest)


def _write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass
class ModelCheckpoint:
    dirpath: str | None = None
    filename: str | None = None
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
        score = (
            direction(self.mode) * values[self.monitor] if self.monitor and validated else epoch
        )
        if validated and not math.isfinite(score):
            raise FloatingPointError(f"Non-finite checkpoint score: {self.monitor}")
        best = folder / "best.ckpt"
        improved = False
        target = None
        removed = None
        periodic = not mid_epoch and self.every_n_epochs and (epoch + 1) % self.every_n_epochs == 0
        archive = folder / f"epoch_{epoch:03d}.ckpt" if periodic else None
        last = folder / "last.ckpt" if self.save_last and not mid_epoch else None
        if self.save_top_k and (validated if self.monitor else not mid_epoch):
            template = self.filename or "best"
            if template == "best" and self.save_top_k != 1:
                template = "ranked_{epoch:03d}_{step}"
            if self.auto_insert_metric_name:
                for key in ("epoch", "step", *values):
                    template = template.replace("{" + key + ":", key + "={" + key + ":").replace(
                        "{" + key + "}", key + "={" + key + "}"
                    )
            path = folder / (template.format(epoch=epoch, step=step, **values) + ".ckpt")
            if (
                self.save_top_k < 0
                or len(self.scores) < self.save_top_k
                or score > min(self.scores.values())
            ):
                if path == folder / "last.ckpt" or path == archive:
                    raise ValueError("Checkpoint filename conflicts with last or periodic archive")
                if str(path) in self.scores and self.save_top_k != 1:
                    path = path.with_name(f"{path.stem}_step_{step}.ckpt")
                improved = not self.scores or score > max(self.scores.values())
                if improved:
                    self.improvements += 1
                target = str(path)
                self.scores[target] = score
                if 0 < self.save_top_k < len(self.scores):
                    removed = min(self.scores, key=self.scores.get)
                    del self.scores[removed]
                if improved:
                    self.best_model_path = str(best)
        if target or last or archive:
            if self.best_model_path and Path(self.best_model_path) != best:
                previous = Path(self.best_model_path)
                _link_checkpoint(previous, best)
                if previous.with_suffix(".json").is_file():
                    _link_checkpoint(previous.with_suffix(".json"), best.with_suffix(".json"))
                if self.best_model_path in self.scores:
                    self.scores[str(best)] = self.scores.pop(self.best_model_path)
                self.best_model_path = str(best)
            state = make_state(self.save_weights_only or mid_epoch)
            if mid_epoch:
                state["mid_epoch"] = True
            if archive:
                self.archives.append(str(archive))
            expired = None
            if self.keep_last_n and len(self.archives) > self.keep_last_n:
                expired = self.archives.pop(0)
            if not self.save_weights_only and not mid_epoch:
                state["archives"] = self.archives
                state["checkpoint"] = (self.scores, self.best_model_path)
            saved = None
            for dest in (target, archive, last):
                if dest:
                    dest = Path(dest)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if saved is None:
                        tmp = dest.with_suffix(".ckpt.tmp")
                        torch.save(state, tmp)
                        tmp.replace(dest)
                        saved = dest
                    else:
                        _link_checkpoint(saved, dest)
                    self.owned.add(str(dest))
                    if self.verbose:
                        log.info("Saved %s", dest)
            if improved:
                if Path(target) != best:
                    _link_checkpoint(target, best)
                run = state.get("run") or {}
                current = {
                    key: value if math.isfinite(value) else None for key, value in values.items()
                }
                _write_json(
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
                        "loss": current.get("val/loss", current.get("loss")),
                        "metrics": current,
                    },
                )
            if (
                expired
                and expired in self.owned
                and Path(expired).parent == folder
                and Path(expired).name.startswith("epoch_")
                and Path(expired).suffix == ".ckpt"
            ):
                Path(expired).unlink(missing_ok=True)
            if state.get("run"):
                self._write_report(state["run"], folder, improved)
            # Never remove checkpoints from another run when resuming.
            if (
                removed in self.owned
                and Path(removed).resolve().parent == folder
                and Path(removed).suffix == ".ckpt"
            ):
                Path(removed).unlink(missing_ok=True)

    def _write_report(self, run, folder, improved):
        best = self.best_model_path
        summary = {
            **run,
            "monitor": self.monitor,
            "mode": self.mode,
            "best_score": max(self.scores.values()) * direction(self.mode)
            if best and self.monitor
            else None,
            "best_model_path": best or None,
            "last_model_path": str(folder / "last.ckpt")
            if self.save_last and (folder / "last.ckpt").exists()
            else None,
        }
        report = Path(summary["output_dir"]) / "run.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        _write_json(report, summary)
        if improved:
            log.info(
                "Best checkpoint: %s (%s=%s)",
                best,
                self.monitor,
                summary["best_score"],
                extra={"epoch_detail": True},
            )


@dataclass
class RichModelSummary:
    max_depth: int = 1

    def show(self, model):
        table = Table("Layer", "Type", "Parameters")
        for name, module in model.named_modules():
            if name and (self.max_depth < 0 or name.count(".") < self.max_depth):
                table.add_row(
                    name, type(module).__name__, f"{sum(p.numel() for p in module.parameters()):,}"
                )
        table.add_row("Total", "", f"{sum(p.numel() for p in model.parameters()):,}")
        print_report(table)


@dataclass
class RichProgressBar:
    live: bool = True

    @contextmanager
    def display(self, fold, parallel=False):
        """Replace raw metric logs with a shared epoch summary."""
        self.console = Console(highlight=False, markup=False)
        self.prefix = Text(f"Fold {fold} | " if fold is not None else "", style="bold bright_cyan")
        self.animate = self.live and self.console.is_terminal and not parallel
        self.active = False

        def compact(record):
            return not getattr(record, "epoch_detail", False)

        handlers = [
            h
            for h in logging.getLogger().handlers
            if isinstance(h, logging.StreamHandler)
            and (h.name == "file" or h.stream in (sys.stdout, sys.stderr))
        ]
        for handler in handlers:
            handler.addFilter(compact)
        try:
            yield
        finally:
            for handler in handlers:
                handler.removeFilter(compact)

    def begin_epoch(self, epoch, total, lr):
        self.epoch_label = Text(f"Epoch {epoch + 1:02d}/{total:02d}", style="bold bright_blue")
        self.lr = lr
        self.results = {}

    def wrap(self, batches, total, label):
        # Mid-epoch validation must not start a second live display.
        if not self.animate or self.active:
            yield from batches
            return
        icon, stage = {"train": ("🚀", "Train"), "val": ("🔍", "Valid"), "test": ("🧪", "Test")}[
            label
        ]
        title = Text.assemble(f"{icon} ", self.prefix, (stage, "bold"))
        if label != "test":
            title.append(" ").append(self.epoch_label)
        self.active = True
        try:
            with Progress(
                TextColumn("{task.description}", markup=True),
                BarColumn(complete_style="bright_blue", finished_style="bright_green"),
                MofNCompleteColumn(),
                TextColumn("{task.percentage:3.0f}%", style="bold bright_green"),
                "ETA",
                TimeRemainingColumn(),
                console=self.console,
                transient=True,
                refresh_per_second=4,
            ) as progress:
                yield from progress.track(batches, total=total, description=title.markup)
        finally:
            self.active = False

    def record(self, stage, scores):
        values = Text()
        for key, value in scores.items():
            if key.endswith("_best"):
                continue
            name = key.lower().split("/")[-1]
            style = None
            if "loss" in name:
                style = "bold bright_red"
            elif name in {"acc", "accuracy"} or name.endswith(("_acc", "_accuracy")):
                style = "bold bright_green"
            if values:
                values.append(" ")
            values.append(f"{key}={value:.4f}", style=style)
        if stage in ("train", "val"):
            label = "Train" if stage == "train" else "Valid"
            self.results[stage] = Text.assemble((label, "bold"), " ", values)
        else:
            print_report(
                Text.assemble("📊 ", self.prefix, (stage.upper(), "bold"), " | ", values),
                console=self.console,
                soft_wrap=True,
            )

    def end_epoch(self, seconds, best):
        parts = [Text.assemble(self.prefix, self.epoch_label), self.results["train"]]
        if "val" in self.results:
            parts.append(self.results["val"])
        parts.extend([Text(f"lr={self.lr:g}", style="bright_cyan"), Text(f"{seconds:.1f}s")])
        if best:
            parts.append(Text("🏆 Best", style="bold bright_yellow"))
        line = Text(" | ").join(parts)
        if not best:
            line.append(" |")
        print_report(line, console=self.console, soft_wrap=True)

    def show_checkpoint(self, path):
        print_report(
            Text.assemble(
                "💾 ", self.prefix, ("Best checkpoint: ", "bold bright_yellow"), str(path)
            ),
            console=self.console,
            soft_wrap=True,
        )
