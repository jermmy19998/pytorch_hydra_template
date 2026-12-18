"""Build models from Hydra configs and define custom model targets."""

from itertools import pairwise

import torch
from torch import nn

from configs import instantiate


def build_model(config, *, restore=False):
    """Skip pretrained downloads when loading a complete checkpoint."""
    if restore and "pretrained" in config:
        return instantiate(config, pretrained=False)
    return instantiate(config)


class SimpleDenseNet(nn.Module):
    """A simple fully-connected neural net for computing predictions."""

    def __init__(
        self,
        input_size: int = 784,
        lin1_size: int = 256,
        lin2_size: int = 256,
        lin3_size: int = 256,
        output_size: int = 10,
    ) -> None:
        super().__init__()
        widths = (input_size, lin1_size, lin2_size, lin3_size)
        layers = []
        for inputs, outputs in pairwise(widths):
            layers.extend([nn.Linear(inputs, outputs), nn.BatchNorm1d(outputs), nn.ReLU()])
        self.model = nn.Sequential(*layers, nn.Linear(lin3_size, output_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.flatten(1))
