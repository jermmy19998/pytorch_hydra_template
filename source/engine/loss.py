"""Build the task loss independently of the model and optimizer."""

from hydra.utils import instantiate


def build_loss(config, device):
    loss = instantiate(config)
    return loss.to(device) if hasattr(loss, "to") else loss
