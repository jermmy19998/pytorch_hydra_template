"""Hydra configuration for timm schedules with warmup measured in epochs."""

from omegaconf import OmegaConf

from configs import instantiate


def build_scheduler(config, optimizer, updates_per_epoch=1):
    if not config:
        return None
    opts = OmegaConf.to_container(config, resolve=True)
    opts.pop("monitor", None)
    interval = opts.pop("interval", "epoch")
    if interval not in ("epoch", "step"):
        raise ValueError("scheduler.interval must be epoch or step")
    warmup = opts.get("warmup_epochs", 0)
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup_epochs must be a non-negative integer")
    if opts.get("warmup_lr", 0) < 0 or opts.get("min_lr", 0) < 0:
        raise ValueError("Warmup and minimum learning rates must be non-negative")
    if opts["sched"] == "cosine":
        # timm adds prefix warmup to the cycle. T_max already includes it.
        opts["num_epochs"] = opts.pop("T_max") - warmup
        if opts["num_epochs"] <= 0:
            raise ValueError("cosine requires warmup_epochs < T_max")
        opts["warmup_prefix"] = True
    elif opts["sched"] == "plateau":
        if interval != "epoch":
            raise ValueError("plateau requires scheduler.interval=epoch")
        opts["plateau_mode"] = opts.pop("mode")
        opts["decay_rate"] = opts.pop("factor")
        opts["patience_epochs"] = opts.pop("patience")
    scheduler, _ = instantiate(opts, _partial_=True)(
        optimizer, step_on_epochs=interval == "epoch", updates_per_epoch=updates_per_epoch
    )
    if scheduler is None:
        raise ValueError(f"Unknown timm scheduler: {opts['sched']}")
    return scheduler


def step_scheduler(scheduler, config, metrics, validated, epoch):
    """Pass completed epochs and only fresh validation metrics to timm."""
    monitor = config.get("monitor")
    metric = None
    if monitor and (validated or not monitor.startswith("val/")):
        metric = metrics.get(monitor)
    scheduler.step(epoch + 1, metric=metric)
