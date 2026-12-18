"""Optional EMA and SWA weight averaging."""

from grayai.callbacks import EMA, SWA


def build_average(model, optimizer, config):
    if config.ema and config.swa:
        raise ValueError("Choose ema=true or swa=true, not both")
    if config.ema:
        return EMA(model, decay=config.ema_decay)
    if config.swa:
        if not 1 <= config.swa_start <= config.epochs:
            raise ValueError("swa_start is a one-based epoch in the training range")
        return SWA(
            model,
            optimizer,
            start_epoch=config.swa_start - 1,
            swa_lr=config.swa_lr,
            anneal_epochs=config.swa_anneal_epochs,
        )
    return None
