"""Optional exponential or stochastic averaging of the unwrapped network."""

from itertools import islice

from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn


def build_average(model, cfg):
    if cfg.ema and cfg.swa:
        raise ValueError("Choose ema=true or swa=true, not both")
    if cfg.ema:
        if not 0 <= cfg.ema_decay < 1:
            raise ValueError("ema_decay must be in [0, 1)")
        average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay))
        average.update_parameters(model)
        return average
    if cfg.swa:
        if cfg.task == "detection":
            raise ValueError(
                "SWA BatchNorm recalibration requires tensor batches; use EMA for Faster R-CNN"
            )
        if not 1 <= cfg.swa_start <= cfg.trainer.max_epochs:
            raise ValueError("swa_start is a one-based epoch in the training range")
        return AveragedModel(model)
    return None


def update_swa(average, model, loader, count, device):
    average.update_parameters(model)
    # Re-estimate BatchNorm statistics on training data, never on validation data.
    update_bn(islice(loader, count), average.module, device=device)
