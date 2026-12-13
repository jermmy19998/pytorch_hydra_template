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
    """Run for 1 train and validation step.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.fast_dev_run = True
        cfg_train.trainer.accelerator = "cpu"
    train(cfg_train)


@RunIf(min_gpus=1)
def test_train_fast_dev_run_gpu(cfg_train: DictConfig) -> None:
    """Run for 1 train and validation step on GPU.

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
    """Check full, unpadded OOF coverage and independent rank RNG states."""
    run_ddp(
        [
            "source/train.py",
            "trainer=ddp_sim",
            "logger=csv",
            "fold=0",
            "data.batch_size=16",
            f"paths.data_dir={tiny_mnist.as_posix()}",
            "trainer.max_epochs=2",
            "seed=0",
            "callbacks.model_checkpoint.save_top_k=0",
            f"hydra.run.dir={tmp_path.as_posix()}/train",
        ],
        timeout=120,
    )
    folder = tmp_path / "train/fold_0"
    with (folder / "csv/metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows) == 5 and rows[-1]["oof/acc"] and not any(k.startswith("test/") for k in rows[-1])
    )
    with (folder / "oof.csv").open() as f:
        ids = [r["sample_id"] for r in csv.DictReader(f)]
    assert len(ids) == len(set(ids)) == 7
    state = torch.load(folder / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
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
    metric_dict_1, first = train(cfg_train)

    files = os.listdir(tmp_path / "fold_0/checkpoints")
    assert "last.ckpt" in files
    assert "best.ckpt" in files

    with open_dict(cfg_train):
        cfg_train.ckpt_path = str(tmp_path / "fold_0/checkpoints" / "last.ckpt")
        cfg_train.trainer.max_epochs = 2

    metric_dict_2, second = train(cfg_train)

    files = os.listdir(tmp_path / "fold_0/checkpoints")
    assert "best.ckpt" in files
    assert "epoch_002.ckpt" not in files

    assert second["global_step"] == 2 * first["global_step"]
    assert metric_dict_2["val/acc_best"] >= metric_dict_1["val/acc_best"]


def test_checkpoint_only(tmp_path, cfg_train):
    """Loading the selected weights reproduces validation without training."""
    from source.dataset.loader import oof_loader
    from source.engine import valid_one_epoch
    from source.engine.checkpoint import load_weights

    HydraConfig().set_config(cfg_train)
    trained, objects = train(cfg_train)
    model = objects["model"]
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    load_weights(model, objects["best_model_path"])
    scores = valid_one_epoch(
        model, oof_loader(cfg_train.data, objects["split"], 8), objects["criterion"], "cpu"
    )
    assert scores["acc"] == pytest.approx(trained["oof/acc"].item())
    assert scores["loss"] == pytest.approx(trained["oof/loss"].item())


@pytest.mark.parametrize("arg", ["train=false", "+train=false", "test=false", "++test=true"])
def test_no_test_switch(arg, monkeypatch):
    import sys

    from source.engine.distributed import distributed_cli

    monkeypatch.setattr(sys, "argv", ["train", arg])
    with pytest.raises(SystemExit, match="removed"):
        distributed_cli(lambda: None, worker=None)()
