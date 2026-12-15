"""Example model for volume classification."""

from torch import nn


class VolumeClassifier(nn.Module):
    """Small example network for batches shaped B,1,D,H,W."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(1, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        return self.layers(x)
