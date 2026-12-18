"""Per-fold logging and GrayAI early stopping."""

import math
from dataclasses import dataclass, field

from grayai.callbacks import EarlyStopping

from source.utils.logging import record_metrics


@dataclass
class TrainingEvents:
    monitor: str
    mode: str
    early: EarlyStopping | None
    progress: object
    loggers: list
    check_finite: bool
    step: int = 0
    best: float | None = None
    metrics: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)
    epoch: int = 0
    stopped: bool = False

    def begin(self, epoch, epochs, lr):
        self.epoch = epoch
        self.current.clear()
        if self.progress:
            self.progress.begin_epoch(epoch, epochs, lr)

    def record(self, stage, scores, *, mid_epoch=False):
        if self.check_finite and not all(math.isfinite(v) for v in scores.values()):
            raise FloatingPointError(f"Non-finite {stage} metrics: {scores}")
        if stage == "val" and not mid_epoch:
            key = self.monitor.removeprefix("val/")
            if key not in scores:
                raise ValueError(f"Missing validation metric {key!r}. Available: {list(scores)}")
            value = scores[key]
            select = {"min": min, "max": max}[self.mode]
            self.best = value if self.best is None else select(self.best, value)
            scores = {**scores, f"{key}_best": self.best}
            self.stopped = self.early is not None and self.early.step(value)
        if not mid_epoch:
            self.current.update({f"{stage}/{k}": v for k, v in scores.items()})
        self.metrics.update(
            record_metrics(stage, scores, epoch=self.epoch, step=self.step, loggers=self.loggers)
        )
        if self.progress:
            self.progress.record(stage, scores)
