import csv
import os
from pathlib import Path

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

from source.train import train
from tests.helpers.run_if import RunIf
from tests.helpers.run_sh_command import run_ddp


def test_train_fast_dev_run(cfg_train: DictConfig) -> None:
    """Run for 1 train, val and test step.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.fast_dev_run = True
        cfg_train.trainer.accelerator = "cpu"
    train(cfg_train)


@RunIf(min_gpus=1)
def test_train_fast_dev_run_gpu(cfg_train: DictConfig) -> None:
    """Run for 1 train, val and test step on GPU.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.fast_dev_run = True
        cfg_train.trainer.accelerator = "gpu"
    train(cfg_train)


@RunIf(min_gpus=1)
@pytest.mark.slow
def test_train_epoch_gpu_amp(cfg_train: DictConfig) -> None:
    """Train 1 epoch on GPU with mixed-precision.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.trainer.accelerator = "gpu"
        cfg_train.trainer.precision = 16
    train(cfg_train)


@pytest.mark.slow
def test_train_epoch_double_val_loop(cfg_train: DictConfig) -> None:
    """Train 1 epoch with validation loop twice per epoch.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.trainer.val_check_interval = 0.5
    train(cfg_train)


@pytest.mark.slow
def test_train_ddp_sim(tmp_path: Path, tiny_mnist) -> None:
    """Train and test a checkpoint under torchrun using tiny offline MNIST-format files."""
    args = [
        "trainer=ddp_sim",
        "logger=csv",
        "data.batch_size=16",
        "data.train_val_test_split=[32,15,17]",
        f"paths.data_dir={tiny_mnist.as_posix()}",
    ]
    results = []
    for stage in ("train", "test"):
        folder = tmp_path / stage
        extra = (
            ["trainer.max_epochs=2", "seed=0"]
            if stage == "train"
            else [
                "train=false",
                "test=true",
                f"ckpt_path={tmp_path.as_posix()}/train/checkpoints/last.ckpt",
            ]
        )
        if stage == "train":
            extra.append("callbacks.model_checkpoint.save_top_k=0")
        run_ddp(
            ["source/train.py", *args, *extra, f"hydra.run.dir={folder.as_posix()}"],
            timeout=120,
        )
        with (folder / "csv/metrics.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == (5 if stage == "train" else 1)
        results.append(rows[-1]["test/acc"])
    assert results[0] and results[0] == results[1]
    state = torch.load(
        tmp_path / "train/checkpoints/last.ckpt", map_location="cpu", weights_only=True
    )
    assert len(state["rank_rng"]) == 2
    assert not torch.equal(state["rank_rng"][0]["rng"], state["rank_rng"][1]["rng"])


@pytest.mark.slow
def test_train_resume(tmp_path: Path, cfg_train: DictConfig) -> None:
    """Run 1 epoch, finish, and resume for another epoch.

    :param tmp_path: The temporary logging path.
    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1

    HydraConfig().set_config(cfg_train)
    metric_dict_1, _ = train(cfg_train)

    files = os.listdir(tmp_path / "checkpoints")
    assert "last.ckpt" in files
    assert "epoch_000.ckpt" in files

    with open_dict(cfg_train):
        cfg_train.ckpt_path = str(tmp_path / "checkpoints" / "last.ckpt")
        cfg_train.trainer.max_epochs = 2

    metric_dict_2, _ = train(cfg_train)

    files = os.listdir(tmp_path / "checkpoints")
    assert "epoch_001.ckpt" in files
    assert "epoch_002.ckpt" not in files

    assert metric_dict_1["train/acc"] < metric_dict_2["train/acc"]
    assert metric_dict_1["val/acc"] < metric_dict_2["val/acc"]


@pytest.mark.slow
def test_checkpoint_only(tmp_path, cfg_train):
    """Testing saved weights should reproduce the score without another optimizer step."""
    HydraConfig().set_config(cfg_train)
    cfg_train.test = True
    trained, _ = train(cfg_train)
    cfg_train.train = False
    cfg_train.ckpt_path = str(tmp_path / "checkpoints" / "last.ckpt")
    tested, objects = train(cfg_train)
    assert objects["optimizer"] is None and objects["global_step"] == 0
    assert set(tested) == {"test/loss", "test/acc"}
    assert tested["test/acc"] > 0
    for key, score in tested.items():
        assert score.item() == pytest.approx(trained[key].item())


def test_checkpoint_required_for_test_only(cfg_train):
    cfg_train.train = False
    cfg_train.test = True
    with pytest.raises(ValueError, match="ckpt_path"):
        train(cfg_train)
