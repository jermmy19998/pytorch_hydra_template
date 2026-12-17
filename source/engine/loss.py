"""Loss construction for a single fold."""

from accelerate.utils import send_to_device

from configs import instantiate


def build_loss(config, device):
    return send_to_device(instantiate(config), device)
