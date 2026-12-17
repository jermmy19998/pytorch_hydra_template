import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def sweep(tmp_path: Path, tiny_mnist):
    return [
        "source/train.py",
        "-m",
        f"paths.data_dir={tiny_mnist.as_posix()}",
        "fold=0",
        f"hydra.sweep.dir={tmp_path.as_posix()}",
    ]


@pytest.mark.slow
def test_model_sweep(sweep) -> None:
    command = [
        *sweep,
        "model=mobilenetv3_small_050,resnet18",
        "model.pretrained=false",
        "trainer.fast_dev_run=true",
        "logger=[]",
    ]
    subprocess.run([sys.executable, *command], check=True)


@pytest.mark.slow
def test_hydra_sweep(sweep) -> None:
    command = [
        *sweep,
        "optimizer.lr=0.005,0.01",
        "trainer.fast_dev_run=true",
        "logger=[]",
    ]

    subprocess.run([sys.executable, *command], check=True)
