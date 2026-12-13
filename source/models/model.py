"""Model architecture. Keep the net prefix for existing checkpoints."""

from torch import nn


class MNISTModule(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)
