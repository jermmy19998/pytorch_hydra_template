import os
from pathlib import Path

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

from source.train import train


def test_train_fast_dev_run(cfg_train: DictConfig) -> None:
    """Run for 1 train and validation step."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.fast_dev_run = True
        cfg_train.trainer.accelerator = "cpu"
    train(cfg_train)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_train_fast_dev_run_gpu(cfg_train: DictConfig) -> None:
    """Run for 1 train and validation step on GPU."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.fast_dev_run = True
        cfg_train.trainer.accelerator = "gpu"
    train(cfg_train)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.slow
def test_train_epoch_gpu_amp(cfg_train: DictConfig) -> None:
    """Train 1 epoch on GPU with mixed-precision."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.trainer.accelerator = "gpu"
        cfg_train.trainer.precision = 16
    train(cfg_train)


@pytest.mark.slow
def test_train_epoch_double_val_loop(cfg_train: DictConfig) -> None:
    """Train 1 epoch with validation loop twice per epoch."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.trainer.val_check_interval = 0.5
    train(cfg_train)


@pytest.mark.slow
def test_train_resume(tmp_path: Path, cfg_train: DictConfig) -> None:
    """Run 1 epoch, finish, and resume for another epoch."""
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.snapshot = False

    HydraConfig().set_config(cfg_train)
    metric_dict_1, first = train(cfg_train)

    files = os.listdir(tmp_path / "fold_0/checkpoints")
    assert "last.ckpt" in files
    assert "best.ckpt" in files

    with open_dict(cfg_train):
        cfg_train.ckpt_path = str(tmp_path / "fold_0/checkpoints" / "last.ckpt")
        cfg_train.paths.output_dir = str(tmp_path / "resumed")
        cfg_train.trainer.max_epochs = 2

    metric_dict_2, second = train(cfg_train)

    files = os.listdir(tmp_path / "resumed/fold_0/checkpoints")
    assert "best.ckpt" in files
    assert "epoch_002.ckpt" not in files

    assert second["global_step"] == 2 * first["global_step"]
    assert metric_dict_2["val/acc_best"] >= metric_dict_1["val/acc_best"]


def test_checkpoint_only(cfg_train):
    """Loading the selected weights reproduces validation without training."""
    from source.dataset.dataloader import build_loader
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
        model, build_loader(objects["split"].valid, cfg_train.data), objects["criterion"], "cpu"
    )
    assert scores["acc"] == pytest.approx(trained["oof/acc"].item())
    assert scores["loss"] == pytest.approx(trained["oof/loss"].item())


@pytest.mark.parametrize("arg", ["train=false", "+train=false", "test=false", "++test=true"])
def test_no_test_switch(arg, monkeypatch):
    import sys

    from source.utils.runtime import training_cli

    monkeypatch.setattr(sys, "argv", ["train", arg])
    with pytest.raises(SystemExit, match="removed"):
        training_cli(lambda: None)()


def test_accelerate_folds(tmp_path, tiny_mnist):
    import os
    import subprocess
    import sys

    import torch

    out = tmp_path / "shared"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "source/train.py",
            "fold=0,1",
            "model=dense",
            "epochs=1",
            "batch_size=8",
            "trainer.accumulate_grad_batches=2",
            "extras.print_config=false",
            "logger=csv",
            f"paths.data_dir={tiny_mnist}",
            f"hydra.run.dir={out}",
        ],
        env={
            **os.environ,
            "ACCELERATE_USE_CPU": "true",
            "OMP_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "USE_LIBUV": "0",
        },
        check=True,
        timeout=120,
    )
    for fold in [0, 1]:
        folder = out / f"fold_{fold}"
        state = torch.load(folder / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
        assert len(state["rank_rng"]) == 2
        assert state["signature"]["world_size"] == 2
        assert not any(key.startswith("module.") for key in state["state_dict"])
        assert (folder / "oof.csv").is_file()
    assert (out / "oof.csv").is_file()


def test_resume_ignores_inactive_settings_and_protects_fold(cfg_train, tmp_path):
    HydraConfig().set_config(cfg_train)
    cfg_train.snapshot = False
    train(cfg_train)
    cfg_train.ckpt_path = str(tmp_path / "fold_0/checkpoints/last.ckpt")
    cfg_train.paths.output_dir = str(tmp_path / "continued")
    cfg_train.trainer.max_epochs = 2
    cfg_train.ema_decay = 0.8
    cfg_train.swa_start = 4
    cfg_train.top_k = 1
    cfg_train.transforms.rgb._target_ = "missing.Unused"
    _, resumed = train(cfg_train)
    assert resumed["global_step"] == 2
    cfg_train.strict_resume = False
    cfg_train.fold = 1
    cfg_train.paths.output_dir = str(tmp_path / "wrong")
    with pytest.raises(ValueError, match="fold or manifest"):
        train(cfg_train)


def test_plain_training_without_optional_modules(cfg_train, monkeypatch):
    import sys

    HydraConfig().set_config(cfg_train)
    cfg_train.oof = cfg_train.snapshot = False
    cfg_train.callbacks = None
    cfg_train.scheduler = None
    for module in ("source.engine.aggregation", "source.engine.oof", "source.utils.snapshot"):
        monkeypatch.setitem(sys.modules, module, None)
    scores, result = train(cfg_train)
    assert "val/acc" in scores and "oof/acc" not in scores
    assert result["inference_path"] is None
