"""Build torchvision pipelines from YAML; sample geometric transforms only during training."""

import torch
from hydra.utils import call as initialize
from torchvision import tv_tensors
from torchvision.transforms import ToTensor, v2


def _pipeline(config, key):
    if config is None:
        from configs import TRANSFORMS

        config = TRANSFORMS
    return initialize(config[key], _convert_="all")


def grayscale_transforms(config=None, *, predict=False):
    ops = [ToTensor(), _pipeline(config, "grayscale")]
    if predict:
        ops.append(valid_transform(config))
    return v2.Compose(ops)


def train_transform(config=None):
    return _pipeline(config, "train")


def valid_transform(config=None):
    return _pipeline(config, "valid")


def validate_input(data):
    kind, size = data.input_type, data.image_size
    if kind not in ("2d", "2.5d", "3d", "rgb"):
        raise ValueError("Expected 2d, rgb, 2.5d or 3d")
    if (
        size is not None
        and not (type(size) is int and size > 0)
        and not (
            hasattr(size, "__len__")
            and len(size) == (3 if kind == "3d" else 2)
            and all(type(v) is int and v > 0 for v in size)
        )
    ):
        raise ValueError("image_size must be positive, null, [H,W] for images or [D,H,W] for 3d")


def resize_input(x, size, normalize):
    rgb = isinstance(x, tv_tensors.Image)
    if size:
        mode = "trilinear" if x.ndim == 4 else "bilinear"
        size = size if type(size) is int else tuple(size)
        x = torch.nn.functional.interpolate(x[None], size=size, mode=mode, align_corners=False)[0]
    if rgb:
        x = normalize(x)
    return x
