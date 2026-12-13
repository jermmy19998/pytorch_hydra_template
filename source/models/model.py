"""Model architecture. Keep the net prefix for existing checkpoints."""

from torch import nn


class MNISTModule(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


class VolumeClassifier(nn.Module):
    """Small example network for batches shaped B,1,D,H,W."""

    def __init__(self, output_size=2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(1, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(16, output_size),
        )

    def forward(self, x):
        return self.layers(x)


def lraspp(num_classes):
    """Torchvision semantic segmentation with an uninitialized MobileNetV3 backbone."""
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large

    return lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=num_classes)


def fasterrcnn(num_classes, size):
    """Resize inside the detector so output coordinates stay in the original image grid."""
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn

    return fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None, num_classes=num_classes, min_size=size, max_size=size
    )
