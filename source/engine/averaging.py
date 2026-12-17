"""Optional EMA and SWA weight averaging."""

from itertools import islice

from grayai.callbacks import EMA
from torch.optim.swa_utils import AveragedModel, update_bn


def build_average(model, config):
    if config.ema and config.swa:
        raise ValueError("Choose ema=true or swa=true, not both")
    if config.ema:
        return EMA(model, decay=config.ema_decay)
    if config.swa:
        if not 1 <= config.swa_start <= config.epochs:
            raise ValueError("swa_start is a one-based epoch in the training range")
        return AveragedModel(model)
    return None


def update_swa(average, model, loader, count, device):
    average.update_parameters(model)
    # Re-estimate BatchNorm statistics on training data, never on validation data.
    update_bn(islice(loader, count), average.module, device=device)
