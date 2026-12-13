"""Build torchvision pipelines from YAML; sample geometric transforms only during training."""

import torch
from torchvision.transforms import ToTensor, v2


def normalization(config, *, rgb=False):
    key = "rgb_" if rgb else ""
    mean, std = config[key + "mean"], config[key + "std"]
    if mean is None and std is None:
        return torch.nn.Identity()
    if (
        not mean
        or not std
        or len(mean) != len(std)
        or min(std) <= 0
        or len(mean) not in ({1, 3} if rgb else {1})
    ):
        raise ValueError("Expected matching mean and positive std for each channel")
    return v2.Normalize(list(mean), list(std))


def mnist_transforms(config=None):
    if config is None:
        from source.config import TRANSFORMS

        config = TRANSFORMS
    return v2.Compose([ToTensor(), normalization(config)])


def augmentation(config):
    ops = []
    for name, op in [
        ("horizontal_flip", v2.RandomHorizontalFlip),
        ("vertical_flip", v2.RandomVerticalFlip),
    ]:
        probability = config[name]
        if not 0 <= probability <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
        if probability:
            ops.append(op(p=probability))
    return v2.Compose(ops) if ops else None
