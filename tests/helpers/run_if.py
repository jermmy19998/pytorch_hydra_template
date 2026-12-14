"""Adapted from:

https://github.com/PyTorchLightning/pytorch-lightning/blob/master/tests/helpers/runif.py
"""

import sys
from importlib.metadata import version
from typing import Any

import pytest
import torch
from packaging.version import Version
from pytest import MarkDecorator

from tests.helpers.package_available import (
    _COMET_AVAILABLE,
    _DEEPSPEED_AVAILABLE,
    _FAIRSCALE_AVAILABLE,
    _IS_WINDOWS,
    _MLFLOW_AVAILABLE,
    _NEPTUNE_AVAILABLE,
    _SH_AVAILABLE,
    _TPU_AVAILABLE,
    _WANDB_AVAILABLE,
)


class RunIf:
    """Skip tests when a requested version, device or optional package is missing."""

    def __new__(
        cls,
        min_gpus: int = 0,
        min_torch: str | None = None,
        max_torch: str | None = None,
        min_python: str | None = None,
        skip_windows: bool = False,
        sh: bool = False,
        tpu: bool = False,
        fairscale: bool = False,
        deepspeed: bool = False,
        wandb: bool = False,
        neptune: bool = False,
        comet: bool = False,
        mlflow: bool = False,
        **kwargs: dict[Any, Any],
    ) -> MarkDecorator:
        reasons = []
        if min_gpus and torch.cuda.device_count() < min_gpus:
            reasons.append(f"GPUs>={min_gpus}")
        if min_torch or max_torch:
            installed = Version(version("torch"))
            if min_torch and installed < Version(min_torch):
                reasons.append(f"torch>={min_torch}")
            if max_torch and installed >= Version(max_torch):
                reasons.append(f"torch<{max_torch}")
        if min_python and Version(".".join(map(str, sys.version_info[:3]))) < Version(min_python):
            reasons.append(f"python>={min_python}")
        if skip_windows and _IS_WINDOWS:
            reasons.append("does not run on Windows")
        requirements = (
            (tpu, _TPU_AVAILABLE, "TPU"),
            (sh, _SH_AVAILABLE, "sh"),
            (fairscale, _FAIRSCALE_AVAILABLE, "fairscale"),
            (deepspeed, _DEEPSPEED_AVAILABLE, "deepspeed"),
            (wandb, _WANDB_AVAILABLE, "wandb"),
            (neptune, _NEPTUNE_AVAILABLE, "neptune"),
            (comet, _COMET_AVAILABLE, "comet"),
            (mlflow, _MLFLOW_AVAILABLE, "mlflow"),
        )
        reasons.extend(
            name for required, available, name in requirements if required and not available
        )
        return pytest.mark.skipif(
            condition=bool(reasons),
            reason=f"Requires: [{' + '.join(reasons)}]",
            **kwargs,
        )
