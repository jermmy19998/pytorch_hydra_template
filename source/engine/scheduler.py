"""Learning-rate policy and epoch stepping."""

from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import ReduceLROnPlateau


def build_scheduler(config, optimizer):
    if not config:
        return None
    options = OmegaConf.to_container(config, resolve=True)
    options.pop("monitor", None)
    return instantiate(options, _partial_=True)(optimizer=optimizer)


def step_scheduler(scheduler, config, metrics, validated):
    if isinstance(scheduler, ReduceLROnPlateau):
        monitor = config.get("monitor", "val/loss")
        if validated or not monitor.startswith("val/"):
            scheduler.step(metrics[monitor])
    elif scheduler is not None:
        scheduler.step()
