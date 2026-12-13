"""Validation decisions and rank-zero reporting for the native training loop."""

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from rich.console import Console
from rich.progress import track
from rich.table import Table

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
    monitor: str | None = None
    mode: str = "min"
    save_last: bool | None = None
    save_top_k: int = 1
    save_weights_only: bool = False
    every_n_epochs: int | None = None
    auto_insert_metric_name: bool = True
    verbose: bool = False
    best_model_path: str = field(default="", init=False)
    scores: dict = field(default_factory=dict, init=False)

    owned: set = field(default_factory=set, init=False)

    def save(self, *, epoch, step, metrics, make_state, default_root_dir="."):
        folder = Path(self.dirpath or Path(default_root_dir) / "checkpoints").resolve()
        folder.mkdir(parents=True, exist_ok=True)
        values = {k: float(v) for k, v in metrics.items()}
        score = direction(self.mode) * values[self.monitor] if self.monitor else epoch
        target = None
        removed = None
        if self.save_top_k and (epoch + 1) % (self.every_n_epochs or 1) == 0:
            template = self.filename or "{epoch}-{step}"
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
                target = str(path)
                self.scores[target] = score
                if 0 < self.save_top_k < len(self.scores):
                    removed = min(self.scores, key=self.scores.get)
                    del self.scores[removed]
                self.best_model_path = max(self.scores, key=self.scores.get)
        if target or self.save_last:
            state = make_state(self.save_weights_only)
            if not self.save_weights_only:
                state["checkpoint"] = (self.scores, self.best_model_path)
            for dest in (target, folder / "last.ckpt" if self.save_last else None):
                if dest:
                    dest = Path(dest)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(".ckpt.tmp")
                    torch.save(state, tmp)
                    tmp.replace(dest)
                    self.owned.add(str(dest))
                    if self.verbose:
                        log.info("Saved %s", dest)
            if state.get("run"):
                self._write_report(state["run"], folder, target)
            # Never remove checkpoints from another run when resuming.
            if (
                removed in self.owned
                and Path(removed).resolve().parent == folder
                and Path(removed).suffix == ".ckpt"
            ):
                Path(removed).unlink(missing_ok=True)

    def _write_report(self, run, folder, target):
        best = self.best_model_path
        summary = {
            **run,
            "monitor": self.monitor,
            "mode": self.mode,
            "best_score": self.scores[best] * direction(self.mode)
            if best and self.monitor
            else None,
            "best_model_path": best or None,
            "last_model_path": str(folder / "last.ckpt") if self.save_last else None,
        }
        report = Path(summary["output_dir"]) / "run.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        tmp = report.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        tmp.replace(report)
        if target and target == best:
            log.info("Best checkpoint: %s (%s=%s)", best, self.monitor, summary["best_score"])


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
        Console().print(table)


class RichProgressBar:
    def wrap(self, batches, total, label):
        return track(batches, total=total, description=label, disable=not Console().is_terminal)
