"""Build the classification loss independently of the model and optimizer."""

from hydra.utils import call as initialize


def build_loss(config, device):
    """Return a callable taking raw model outputs and targets."""
    loss = initialize(config)
    return loss.to(device) if hasattr(loss, "to") else loss
