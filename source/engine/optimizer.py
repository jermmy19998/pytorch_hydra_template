"""Customize trainable parameters and parameter groups here."""

from hydra.utils import instantiate


def build_optimizer(config, model):
    params = [p for p in model.parameters() if p.requires_grad]
    return instantiate(config, _partial_=True)(params=params)
