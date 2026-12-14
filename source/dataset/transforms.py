"""Build torchvision pipelines from YAML; sample geometric transforms only during training."""

import torch
from torchvision import tv_tensors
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


def _config(config):
    if config is None:
        from source.config import TRANSFORMS

        return TRANSFORMS
    return config


def mnist_transforms(config=None):
    return v2.Compose([ToTensor(), normalization(_config(config))])


def train_transform(config=None):
    """Augment preprocessed images and their masks or boxes together."""
    config = _config(config)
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
    return v2.Compose(ops) if ops else v2.Identity()


def valid_transform(config=None):
    """Keep preprocessed validation and OOF samples unchanged by default."""
    return v2.Identity()


def validate_input(data):
    kind, size = data.input_type, data.image_size
    if kind not in ("2d", "2.5d", "3d", "rgb"):
        raise ValueError("Expected 2d, rgb, 2.5d or 3d")
    if data.task in ("segmentation", "detection"):
        if (
            kind != "rgb"
            or type(size) is not int
            or size < 64
            or type(data.num_classes) is not int
            or not 2 <= data.num_classes <= 65536
        ):
            raise ValueError(
                "Spatial tasks require RGB, image_size >= 64 and 2 to 65536 classes including background"
            )
        if data.task == "detection" and any(
            data.transforms[k] is not None for k in ("rgb_mean", "rgb_std")
        ):
            raise ValueError("Faster R-CNN normalizes RGB internally; do not normalize twice")
    elif (
        size is not None
        and not (type(size) is int and size > 0)
        and not (
            kind == "3d"
            and hasattr(size, "__len__")
            and len(size) == 3
            and all(type(v) is int and v > 0 for v in size)
        )
    ):
        raise ValueError("image_size must be positive, null, or [D,H,W] for 3d")


def resize_input(x, size, normalize):
    rgb = isinstance(x, tv_tensors.Image)
    if size:
        mode = "trilinear" if x.ndim == 4 else "bilinear"
        size = size if type(size) is int else tuple(size)
        x = torch.nn.functional.interpolate(x[None], size=size, mode=mode, align_corners=False)[0]
    if rgb:
        x = normalize(x)
    return x
