import os
from pathlib import Path

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

from source.engine.checkpoint import _load_checkpoint, resume_file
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
        cfg_train.training.epochs = 1
        cfg_train.trainer.accelerator = "gpu"
        cfg_train.trainer.precision = 16
    train(cfg_train)


@pytest.mark.slow
def test_train_epoch_double_val_loop(cfg_train: DictConfig) -> None:
    """Train 1 epoch with validation loop twice per epoch."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.training.epochs = 1
        cfg_train.trainer.val_check_interval = 0.5
    train(cfg_train)


@pytest.mark.slow
def test_train_resume(tmp_path: Path, cfg_train: DictConfig) -> None:
    """Run 1 epoch, finish, and resume for another epoch."""
    with open_dict(cfg_train):
        cfg_train.training.epochs = 1
        cfg_train.snapshot = False

    HydraConfig().set_config(cfg_train)
    metric_dict_1, first = train(cfg_train)

    files = os.listdir(tmp_path / "fold_0/checkpoints")
    assert "last.ckpt" in files
    assert "best.ckpt" in files

    with open_dict(cfg_train):
        cfg_train.ckpt_path = str(tmp_path / "fold_0/checkpoints" / "last.ckpt")
        cfg_train.paths.output_dir = str(tmp_path / "resumed")
        cfg_train.training.epochs = 2

    metric_dict_2, second = train(cfg_train)

    files = os.listdir(tmp_path / "resumed/fold_0/checkpoints")
    assert "best.ckpt" in files
    assert "epoch_002.ckpt" not in files

    assert second["global_step"] == 2 * first["global_step"]
    assert metric_dict_2["val/acc_best"] >= metric_dict_1["val/acc_best"]


@pytest.mark.parametrize("extension", ["pt", "torchscript"])
def test_checkpoint_extension(cfg_train, tmp_path, extension, monkeypatch):
    import json

    import hydra

    from source.engine.checkpoint import load_weights
    from source.inference import inference, resolve_checkpoints

    HydraConfig().set_config(cfg_train)
    cfg_train.snapshot = False
    cfg_train.callbacks.model_checkpoint.extension = extension
    cfg_train.callbacks.early_stopping.stopping_threshold = -1.0
    cfg_train.training.epochs = 2
    scores, result = train(cfg_train)
    folder = tmp_path / "fold_0"
    directory = folder / "checkpoints"
    best = directory / f"best.{extension}"
    last = directory / f"last.{extension}"
    assert result["global_step"] == 1 and "oof/acc" in scores
    assert result["best_model_path"] == str(best)
    assert (directory / f"epoch_000.{extension}").is_file()
    assert not list(directory.glob("*.ckpt"))
    assert json.loads((directory / "best.json").read_text())["checkpoint"] == best.name
    assert json.loads((folder / "run.json").read_text())["last_model_path"] == str(last)
    if extension == "torchscript":
        model = torch.jit.load(str(best))
        images = torch.randn(2, 1, 28, 28)
        torch.testing.assert_close(model(images), result["model"].eval()(images))
    else:
        torch.testing.assert_close(
            torch.load(last, weights_only=True), result["model"].state_dict()
        )
    assert "optimizer" in _load_checkpoint(last, resume=True)

    with hydra.initialize(config_path="../configs"):
        job = hydra.compose(config_name="inference")
    job.cv_dir = str(tmp_path)
    job.paths.data_dir = cfg_train.data.data_dir
    job.output_file = str(tmp_path / "predictions.csv")
    assert resolve_checkpoints(job)[0] == [best]
    inference(job)
    assert len(Path(job.output_file).read_text().splitlines()) == 33

    cfg_train.ckpt_path = str(last)
    cfg_train.paths.output_dir = str(tmp_path / "continued")
    new_extension = "pt" if extension == "torchscript" else "torchscript"
    cfg_train.callbacks.model_checkpoint.extension = new_extension
    monkeypatch.setattr("source.train.validate", lambda *args: {"acc": 0.0, "loss": 1.0})
    _, resumed = train(cfg_train)
    assert resumed["global_step"] == 2
    winner = Path(resumed["inference_path"])
    assert winner.name == f"best.{new_extension}"
    info = json.loads(winner.with_suffix(".json").read_text())
    assert info["checkpoint"] == winner.name and info["epoch"] == 0
    load_weights(resumed["model"], winner)
    torch.testing.assert_close(resumed["model"].state_dict(), result["model"].state_dict())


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
    scores, loss, _, _ = valid_one_epoch(
        model, build_loader(objects["split"].valid, cfg_train.data), objects["criterion"], "cpu"
    )
    assert scores["acc"] == pytest.approx(trained["oof/acc"].item())
    assert loss == pytest.approx(trained["oof/loss"].item())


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
            "trainer.limit_train_batches=3",
            "trainer.precision=bf16",
            "trainer.gradient_clip_val=1.0",
            "transforms.train.transforms.0.p=0.5",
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
        state = _load_checkpoint(folder / "checkpoints/last.ckpt", resume=True)
        assert state["global_step"] == 2
        assert not state.get("scaler")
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
    cfg_train.training.epochs = 2
    cfg_train.training.ema_decay = 0.8
    cfg_train.training.swa_start = 4
    cfg_train.top_k = 1
    _, resumed = train(cfg_train)
    assert resumed["global_step"] == 2
    cfg_train.strict_resume = False
    cfg_train.training.fold = 1
    cfg_train.paths.output_dir = str(tmp_path / "wrong")
    with pytest.raises(ValueError, match="fold or manifest"):
        train(cfg_train)


def test_plain_training_without_optional_modules(cfg_train, monkeypatch):
    import sys

    HydraConfig().set_config(cfg_train)
    cfg_train.oof = cfg_train.snapshot = False
    cfg_train.callbacks = None
    cfg_train.scheduler = None
    for module in ("source.engine.aggregation", "grayai.inference", "grayai.utils.snapshot"):
        monkeypatch.setitem(sys.modules, module, None)
    scores, result = train(cfg_train)
    assert "val/acc" in scores and "oof/acc" not in scores
    assert result["inference_path"] is None


def test_plateau_resume_keeps_patience(cfg_train, tmp_path, monkeypatch):
    from source import engine

    def constant_scores(*args, **kwargs):
        return {"acc": 0.5}, 1.0, None, None

    monkeypatch.setattr(engine, "valid_one_epoch", constant_scores)
    HydraConfig().set_config(cfg_train)
    cfg_train.snapshot = cfg_train.oof = False
    cfg_train.scheduler.warmup_epochs = 1
    cfg_train.scheduler.patience = 1
    cfg_train.training.epochs = 3
    _, first = train(cfg_train)
    assert first["scheduler"].lr_scheduler.num_bad_epochs == 1
    cfg_train.ckpt_path = str(tmp_path / "fold_0/checkpoints/last.ckpt")
    cfg_train.paths.output_dir = str(tmp_path / "continued")
    cfg_train.training.epochs = 4
    _, resumed = train(cfg_train)
    expected = cfg_train.training.lr * cfg_train.scheduler.factor
    assert resumed["scheduler"].optimizer.param_groups[0]["lr"] == pytest.approx(expected)


@pytest.mark.parametrize("interval", ["epoch", "step"])
def test_extend_cosine_resume(cfg_train, tmp_path, interval):
    import hydra

    HydraConfig().set_config(cfg_train)
    with hydra.initialize(config_path="../configs"):
        cfg_train.scheduler = hydra.compose(config_name="train").scheduler
    cfg_train.scheduler.interval = interval
    cfg_train.trainer.limit_train_batches = 2
    cfg_train.snapshot = cfg_train.oof = False
    train(cfg_train)
    cfg_train.ckpt_path = str(tmp_path / "fold_0/checkpoints/last.ckpt")
    cfg_train.paths.output_dir = str(tmp_path / "continued")
    cfg_train.training.epochs = 3
    _, state = train(cfg_train)
    assert state["scheduler"].t_initial == (3 if interval == "epoch" else 6)
    assert state["global_step"] == 6
    assert state["scheduler"].optimizer.param_groups[0]["lr"] == pytest.approx(0.0)
    cfg_train.paths.output_dir = str(tmp_path / "changed")
    with open_dict(cfg_train.data.loader):
        cfg_train.data.loader.drop_last = True
    with pytest.raises(ValueError, match="Resume settings differ"):
        train(cfg_train)


def test_loss_only_training(cfg_train):
    from omegaconf import OmegaConf

    HydraConfig().set_config(cfg_train)
    cfg_train.metric = OmegaConf.create({"monitor": "val/loss", "mode": "min"})
    scores, _ = train(cfg_train)
    assert {"train/loss", "val/loss", "oof/loss"} <= scores.keys()
    assert not any(key.endswith("/acc") for key in scores)


def test_grayai_resume_early_stop_and_weights(cfg_train, tmp_path, monkeypatch):
    from grayai.callbacks import SaveCheckpoint

    HydraConfig().set_config(cfg_train)
    cfg_train.snapshot = cfg_train.oof = False
    cfg_train.training.epochs = 2
    cfg_train.callbacks.early_stopping.patience = 2
    monkeypatch.setattr("source.train.validate", lambda *args: {"acc": 0.5, "loss": 1.0})
    train(cfg_train)
    last = tmp_path / "fold_0/checkpoints/last.ckpt"
    raw = torch.load(last, map_location="cpu", weights_only=True)
    saver = SaveCheckpoint(tmp_path, mode="max", format="ckpt")
    saver.load_state_dict(raw)
    assert saver.best_score == 0.5 and saver.best_epoch == 0
    assert "model" in raw and "optimizer" in raw
    assert _load_checkpoint(last, resume=True)["early"]["num_bad_steps"] == 1
    cfg_train.ckpt_path = str(last)
    cfg_train.training.epochs = 5
    cfg_train.paths.output_dir = str(tmp_path / "resumed")
    _, resumed = train(cfg_train)
    assert resumed["global_step"] == 3
    resume_file(last).unlink()
    resume_file(last).write_bytes(resume_file(last.with_name("best.ckpt")).read_bytes())
    with pytest.raises(ValueError, match="does not match"):
        _load_checkpoint(last, resume=True)
    resume_file(last).unlink()
    cfg_train.paths.output_dir = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="resume file"):
        train(cfg_train)


@pytest.mark.parametrize("extension", ["ckpt", "pt", "torchscript"])
def test_grayai_weights_only(cfg_train, tmp_path, extension):
    HydraConfig().set_config(cfg_train)
    cfg_train.snapshot = False
    cfg_train.callbacks.model_checkpoint.extension = extension
    cfg_train.callbacks.model_checkpoint.save_weights_only = True
    scores, result = train(cfg_train)
    assert "oof/acc" in scores
    assert not list(tmp_path.rglob("*.resume"))
    state = _load_checkpoint(result["best_model_path"])
    assert "optimizer" not in state
    torch.testing.assert_close(state["state_dict"], result["model"].state_dict())
