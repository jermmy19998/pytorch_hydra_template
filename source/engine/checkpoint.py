"""Load inference weights, including TorchScript and averaged models."""

from pathlib import Path

import torch
from grayai.utils import load_weights as load_model_weights


def load_weights(model, path):
    if Path(path).suffix == ".torchscript":
        weights = torch.jit.load(str(path), map_location="cpu").state_dict()
    else:
        weights = torch.load(path, map_location="cpu", weights_only=True)
        average = weights.get("ema_model") or weights.get("swa_model")
        if average and average["model"] is not None:
            weights = {k: v for k, v in average["model"].items() if k != "n_averaged"}
    load_model_weights(model, weights)
