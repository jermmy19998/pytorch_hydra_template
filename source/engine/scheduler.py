"""Native PyTorch learning-rate schedules with optional linear warmup."""

from hydra.utils import call as initialize
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau


def build_scheduler(config, optimizer, updates_per_epoch=1):
    if not config:
        return None
    opts = OmegaConf.to_container(config, resolve=True)
    opts.pop("monitor", None)
    interval = opts.pop("interval", "epoch")
    if interval not in ("epoch", "step"):
        raise ValueError("scheduler.interval must be epoch or step")
    epochs = opts.pop("warmup_epochs", 0)
    if type(epochs) is not int or epochs < 0:
        raise ValueError("warmup_epochs must be a non-negative integer")
    start = opts.pop("warmup_lr", 0.0)
    if start < 0 or opts.get("min_lr", 0) < 0:
        raise ValueError("Warmup and minimum learning rates must be non-negative")
    scale = updates_per_epoch if interval == "step" else 1
    if opts["_target_"] == "torch.optim.lr_scheduler.CosineAnnealingLR":
        opts["T_max"] = (opts["T_max"] - epochs) * scale
        if opts["T_max"] <= 0:
            raise ValueError("cosine requires warmup_epochs < T_max")
        opts["eta_min"] = opts.pop("min_lr", 0.0)
    scheduler = initialize(opts, _partial_=True)(optimizer=optimizer)
    if isinstance(scheduler, ReduceLROnPlateau) and interval != "epoch":
        raise ValueError("plateau requires scheduler.interval=epoch")
    # Plateau requires a metric and cannot participate in SequentialLR.
    if epochs:
        scheduler.warmup_steps = epochs * scale
        scheduler.warmup_lrs = [group["lr"] for group in optimizer.param_groups]
        for group in optimizer.param_groups:
            group["lr"] = start
    return scheduler


def step_scheduler(scheduler, config, metrics, validated, epoch):
    """Advance once per completed epoch or successful optimizer update (zero-based)."""
    if scheduler is None:
        return
    if epoch < getattr(scheduler, "warmup_steps", 0):
        fraction = (epoch + 1) / scheduler.warmup_steps
        start = config.get("warmup_lr", 0.0)
        for group, base in zip(
            scheduler.optimizer.param_groups, scheduler.warmup_lrs, strict=True
        ):
            group["lr"] = start + (base - start) * fraction
        return
    if isinstance(scheduler, ReduceLROnPlateau):
        monitor = config.monitor
        if (validated or not monitor.startswith("val/")) and monitor in metrics:
            scheduler.step(metrics[monitor])
    elif not isinstance(scheduler, CosineAnnealingLR) or scheduler.last_epoch < scheduler.T_max:
        scheduler.step()
