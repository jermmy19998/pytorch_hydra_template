"""Build native timm schedulers; all configured durations are in epochs."""

from hydra.utils import call as initialize
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import ReduceLROnPlateau


def build_scheduler(config, optimizer, updates_per_epoch=1):
    if not config:
        return None
    opts = OmegaConf.to_container(config, resolve=True)
    opts.pop("monitor", None)
    interval = opts.pop("interval", "epoch")
    if interval not in ("epoch", "step"):
        raise ValueError("scheduler.interval must be epoch or step")
    if opts["_target_"].startswith("timm."):
        if opts["warmup_lr"] < 0 or opts["min_lr"] < 0:
            raise ValueError("Warmup and minimum learning rates must be non-negative")
        scale = updates_per_epoch if interval == "step" else 1
        warmup = opts.pop("warmup_epochs")
        if type(warmup) is not int or warmup < 0:
            raise ValueError("warmup_epochs must be a non-negative integer")
        opts.update(
            warmup_t=warmup * scale,
            warmup_lr_init=opts.pop("warmup_lr"),
            lr_min=opts.pop("min_lr"),
        )
        if "T_max" in opts:
            duration = opts.pop("T_max") - warmup
            if duration <= 0:
                raise ValueError("cosine requires warmup_epochs < T_max")
            opts.update(
                t_initial=duration * scale, warmup_prefix=True, t_in_epochs=interval == "epoch"
            )
        else:
            if interval != "epoch":
                raise ValueError("plateau requires scheduler.interval=epoch")
            opts.update(decay_rate=opts.pop("factor"), patience_t=opts.pop("patience"))
    return initialize(opts, _partial_=True)(optimizer=optimizer)


def step_scheduler(scheduler, config, metrics, validated, epoch):
    if scheduler is None or config.get("interval") == "step":
        return
    monitor = config.get("monitor", "val/loss")
    value = metrics.get(monitor) if validated or not monitor.startswith("val/") else None
    if hasattr(scheduler, "step_update"):
        scheduler.step(epoch + 1, metric=float(value) if value is not None else None)
    elif isinstance(scheduler, ReduceLROnPlateau):
        if value is not None:
            scheduler.step(value)
    else:
        scheduler.step()
