"""Transforms shared by MNIST train, validation and test splits."""

from torchvision import transforms


def mnist_transforms():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
