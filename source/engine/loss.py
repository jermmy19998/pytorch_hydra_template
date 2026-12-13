"""Build the task loss independently of the model and optimizer."""

from hydra.utils import instantiate


def build_loss(config, device):
    return instantiate(config).to(device)
