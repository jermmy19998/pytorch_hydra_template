"""Task contracts for model inputs, loss, and CPU predictions. No epoch scheduling."""

from itertools import chain

import torch

from .metrics import (
    ClassificationMetrics,
    DetectionMetrics,
    RegressionMetrics,
    SegmentationMetrics,
)


class Classification:
    meter = ClassificationMetrics
    losses = ("torch.nn.CrossEntropyLoss",)
    allow_loss_monitor = True
    combine = staticmethod(torch.cat)

    @staticmethod
    def inputs(batch, device):
        images = batch if torch.is_tensor(batch) else batch[0]
        return images.to(device, non_blocking=True)

    @staticmethod
    def prepare(batch, device):
        x, y = batch
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    @staticmethod
    def forward(model, images):
        return model(images)

    @classmethod
    def step(cls, model, images, targets, criterion):
        logits = cls.forward(model, images)
        return criterion(logits, targets), logits

    @staticmethod
    def predict(logits):
        return logits.float().softmax(dim=1)

    @staticmethod
    def cpu(values):
        return values.cpu()


class Regression(Classification):
    meter = RegressionMetrics
    losses = ("torch.nn.MSELoss", "torch.nn.L1Loss")

    @staticmethod
    def predict(logits):
        if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
            return logits.float().reshape(-1)
        raise ValueError("Regression requires a scalar output per sample")

    @classmethod
    def prepare(cls, batch, device):
        images, targets = super().prepare(batch, device)
        if targets.numel() != len(images):
            raise ValueError("Expected one regression target per sample")
        return images, targets.float().reshape(-1)

    @classmethod
    def forward(cls, model, images):
        return cls.predict(model(images))


class Segmentation(Classification):
    meter = SegmentationMetrics

    @staticmethod
    def forward(model, images):
        result = model(images)
        return result["out"] if isinstance(result, dict) else result


class Detection(Classification):
    meter = DetectionMetrics
    losses = ("builtins.sum",)
    allow_loss_monitor = False

    @staticmethod
    def inputs(batch, device):
        return [x.to(device, non_blocking=True) for x in batch]

    @staticmethod
    def prepare(batch, device):
        images, targets = batch
        return (
            [image.to(device, non_blocking=True) for image in images],
            [
                {k: v.to(device, non_blocking=True) for k, v in target.items()}
                for target in targets
            ],
        )

    @staticmethod
    def step(model, images, targets, criterion):
        if model.training:
            losses = model(images, targets)
            return (criterion or sum)(losses.values()), None
        return None, model(images)

    @staticmethod
    def predict(outputs):
        return outputs

    @staticmethod
    def cpu(values):
        return [{k: v.cpu() for k, v in item.items()} for item in values]

    @staticmethod
    def combine(values):
        return list(chain.from_iterable(values))


TASKS = {
    "classification": Classification,
    "regression": Regression,
    "segmentation": Segmentation,
    "detection": Detection,
}


def validate_task(cfg):
    """Reject incompatible built-in presets without restricting custom targets."""
    adapter = TASKS[cfg.task]
    if cfg.data.task != cfg.task:
        raise ValueError("data.task must match task")
    loss = cfg.loss._target_
    meter = cfg.metric.meter._target_
    known_losses = {item for task in TASKS.values() for item in task.losses}
    known_meters = {task.meter.__name__ for task in TASKS.values()}
    name = meter.rsplit(".", 1)[-1]
    if loss in known_losses and loss not in adapter.losses:
        raise ValueError(f"Incompatible loss for task={cfg.task}: {loss}")
    if (name in known_meters and name != adapter.meter.__name__) or (
        name == "loss_meter" and not adapter.allow_loss_monitor
    ):
        raise ValueError(f"Incompatible metric for task={cfg.task}: {name}")
