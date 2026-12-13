"""Regression tests for the native runtime without external services."""

import csv
from importlib.util import find_spec

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from source.engine.callbacks import EarlyStopping, ModelCheckpoint
from source.engine.loggers import CSVLogger, TensorBoardLogger
from source.engine.metrics import ClassificationMetrics
from source.train import train
from source.utils.logging_utils import record_metrics


def test_patience_counts_checks():
    stop = EarlyStopping("acc", mode="max", patience=2, min_delta=0.01)
    assert not stop.check({"acc": 0.7})
    assert not stop.check({"acc": 0.705})
    assert stop.check({"acc": 0.69})
    assert not stop.check({"acc": 0.8})
    assert stop.wait == 0
    assert stop.check({"acc": float("nan")})


def test_top_k_last_and_best(tmp_path):
    cb = ModelCheckpoint(dirpath=str(tmp_path), monitor="loss", save_last=True, save_top_k=2)
    for i, loss in enumerate([1.0, 0.2, 0.3, 0.9]):
        cb.save(
            epoch=i, step=i, metrics={"loss": loss}, make_state=lambda _, epoch=i: {"epoch": epoch}
        )
    assert len(list(tmp_path.glob("*.ckpt"))) == 3
    assert torch.load(cb.best_model_path, weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "last.ckpt", weights_only=True)["epoch"] == 3


def test_weighted_metrics_and_csv(tmp_path):
    logger = CSVLogger(tmp_path)
    meter = ClassificationMetrics("cpu")
    for loss, preds in [(1.0, [0, 0, 1]), (3.0, [1])]:
        meter.update(torch.tensor(loss), torch.tensor(preds), torch.zeros(len(preds)))
    record_metrics("val", meter.compute(), epoch=0, step=1, loggers=[logger])
    logger.close()
    with (tmp_path / "csv" / "metrics.csv").open() as f:
        row = next(csv.DictReader(f))
    assert float(row["val/loss"]) == 1.5
    assert float(row["val/acc"]) == 0.5


@pytest.mark.skipif(find_spec("tensorboard") is None, reason="optional TensorBoard SDK")
def test_tensorboard(tmp_path):
    logger = TensorBoardLogger(str(tmp_path))
    logger.log_hyperparams({"lr": 0.01})
    logger.log_metrics({"val/acc": 0.5}, 1)
    logger.close()
    assert list(tmp_path.glob("events.out.*"))


@pytest.mark.slow
def test_resume_matches_two_continuous_epochs(cfg_train, tmp_path, tiny_mnist):
    cfg_train.data.data_dir = str(tiny_mnist)
    cfg_train.data.train_val_test_split = [32, 15, 17]
    cfg_train.data.batch_size = 16
    cfg_train.data.num_workers = 2
    HydraConfig().set_config(cfg_train)
    cfg_train.trainer.max_epochs = 2
    cfg_train.trainer.limit_train_batches = 2
    cfg_train.trainer.limit_val_batches = 1
    _, full = train(cfg_train)
    cfg_train.paths.output_dir = str(tmp_path / "resume")
    cfg_train.trainer.max_epochs = 1
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "source.engine.loggers.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    train(cfg_train)
    cfg_train.ckpt_path = str(tmp_path / "resume" / "checkpoints" / "last.ckpt")
    cfg_train.trainer.max_epochs = 2
    _, resumed = train(cfg_train)
    assert resumed["global_step"] == full["global_step"] == 4
    assert resumed["scheduler"].state_dict() == full["scheduler"].state_dict()
    for k, v in full["model"].state_dict().items():
        torch.testing.assert_close(v, resumed["model"].state_dict()[k], rtol=0, atol=0)


def test_epoch_functions_with_plain_pytorch():
    from source.engine import train_one_epoch, valid_one_epoch

    model = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.zeros_(model.weight)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = [(torch.eye(2), torch.tensor([0, 1]))]
    before = valid_one_epoch(model, loader, criterion, "cpu")
    train_scores = train_one_epoch(model, loader, criterion, optimizer, "cpu")
    assert model.training and train_scores == before
    weights = model.weight.detach().clone()
    after = valid_one_epoch(model, loader, criterion, "cpu")
    assert not model.training and after["loss"] < before["loss"]
    assert after["acc"] == 1.0
    torch.testing.assert_close(weights, model.weight)


@pytest.mark.skipif(find_spec("swanlab") is None, reason="optional SwanLab SDK")
def test_swanlab_offline(tmp_path):
    from source.engine.loggers import SwanLabLogger

    logger = SwanLabLogger("test", str(tmp_path))
    try:
        logger.log_hyperparams({"seed": 42})
        logger.log_metrics({"epoch": 0, "train/loss": 1.0}, 1)
        logger.log_metrics({"epoch": 0, "val/acc": 0.75}, 1)
    finally:
        logger.close()
    assert len(list(tmp_path.glob("run-*/files/config.yaml"))) == 1
    assert list(tmp_path.glob("run-*/*.swanlab"))


@pytest.mark.parametrize("stop_mid_epoch", [True, False])
def test_validation_schedule(cfg_train, tiny_mnist, monkeypatch, stop_mid_epoch):
    """One validation path handles mid-epoch checks, epoch ends and the final test."""
    from omegaconf import open_dict

    from source import engine

    HydraConfig().set_config(cfg_train)
    cfg_train.data.data_dir = str(tiny_mnist)
    cfg_train.data.train_val_test_split = [32, 15, 17]
    cfg_train.data.batch_size = 8
    cfg_train.trainer.limit_train_batches = 4
    cfg_train.trainer.limit_val_batches = 1
    cfg_train.trainer.limit_test_batches = 2
    with open_dict(cfg_train):
        cfg_train.trainer.val_check_interval = 0.5
        cfg_train.callbacks.early_stopping.stopping_threshold = -1.0
        cfg_train.callbacks.early_stopping.check_on_train_epoch_end = not stop_mid_epoch
    calls = []
    original = engine.valid_one_epoch

    def count_batches(model, loader, *args, **kwargs):
        items = list(loader)
        calls.append(len(items))
        return original(model, items, *args, **kwargs)

    monkeypatch.setattr(engine, "valid_one_epoch", count_batches)
    metrics, objects = train(cfg_train)
    assert calls == ([1, 2] if stop_mid_epoch else [1, 1, 2])
    assert objects["global_step"] == (2 if stop_mid_epoch else 4)
    assert {"val/acc_best", "train/loss", "test/acc"} <= metrics.keys()


def test_validation_predictions_and_no_collectives(monkeypatch):
    from source.engine import predict_one_epoch, valid_one_epoch

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2))
    loader = [(torch.eye(2), torch.tensor([1, 0]))]
    loss = torch.nn.CrossEntropyLoss()
    expected = valid_one_epoch(model, loader, loss, "cpu")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    for name in ("broadcast", "all_reduce"):
        monkeypatch.setattr(
            torch.distributed, name, lambda *a: pytest.fail("Unexpected collective")
        )
    scores, predictions, targets = valid_one_epoch(
        model, loader, loss, "cpu", sync_dist=False, return_predictions=True
    )
    assert scores == expected
    torch.testing.assert_close(targets, loader[0][1])
    torch.testing.assert_close(predictions, predict_one_epoch(model, loader, "cpu"))


def test_csv_custom_metrics(tmp_path):
    logger = CSVLogger(tmp_path)
    logger.log_metrics({"epoch": 0, "train/loss": 0.2}, 1)
    logger.log_metrics({"epoch": 0, "val/dice": 0.9}, 1)
    logger.close()
    with (tmp_path / "csv/metrics.csv").open() as f:
        first, second = csv.DictReader(f)
    assert first["train/loss"] == "0.2" and second["val/dice"] == "0.9"


def test_run_identity_and_best_checkpoint(cfg_train, tmp_path, tiny_mnist):
    import json
    from zipfile import ZipFile

    import yaml

    HydraConfig().set_config(cfg_train)
    cfg_train.data.data_dir = str(tiny_mnist)
    cfg_train.data.train_val_test_split = [32, 15, 17]
    cfg_train.data.batch_size = 8
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "source.engine.loggers.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    for seed in (0, 42):
        cfg_train.seed = seed
        folder = tmp_path / cfg_train.run_id
        cfg_train.paths.output_dir = str(folder)
        metrics, objects = train(cfg_train)
        report = json.loads((folder / "run.json").read_text())
        params = yaml.safe_load((folder / "csv/hparams.yaml").read_text())
        assert report["run_name"] == params["run_name"] == folder.name
        assert report["best_model_path"] == objects["best_model_path"]
        assert report["best_score"] == pytest.approx(metrics["val/acc"].item())
        saved = torch.load(report["best_model_path"], weights_only=True, map_location="cpu")
        assert saved["run"]["seed"] == seed
        assert saved["run"]["run_name"] == folder.name
        assert saved["run"]["snapshot_id"] == report["snapshot_id"] == params["snapshot_id"]
        with ZipFile(report["snapshot_path"]) as archive:
            config = yaml.safe_load(archive.read("resolved.yaml"))
            assert config["seed"] == seed
            assert "source/engine/metrics.py" in archive.namelist()
            assert "source/models/model.py" in archive.namelist()
            assert (
                json.loads(archive.read("manifest.json"))["data_sha256"] == report["data_sha256"]
            )
            assert not any(n.startswith("configs/local/") for n in archive.namelist())
    assert len(list(tmp_path.glob("*/run.json"))) == 2


def test_compact_progress(capsys):
    from source.engine.callbacks import RichProgressBar

    progress = RichProgressBar(live=False)
    with progress.display(fold=0):
        progress.begin_epoch(0, 2, 0.001)
        assert list(progress.wrap(range(2), 2, "train")) == [0, 1]
        progress.record("train", {"loss": 0.123456})
        progress.record("val", {"f1": 0.9, "f1_best": 0.9})
        progress.end_epoch(2.1, True)
        progress.begin_epoch(1, 2, 0.0005)
        progress.record("train", {"loss": 0.1})
        progress.end_epoch(1.0, False)
        progress.record("oof", {"f1": 0.9})
    first, second, oof = capsys.readouterr().out.splitlines()
    assert first.startswith("Fold 0 | Epoch 01/02 | Train loss=0.1235 | Valid f1=0.9000 |")
    assert first.endswith(" | 🏆 Best")
    assert second.endswith("1.0s |")
    assert "Valid" not in second and "🏆" not in second
    assert oof == "📊 Fold 0 | OOF | f1=0.9000"


def test_training_log_matches_terminal(tmp_path, tiny_mnist):
    import re
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "source/train.py",
            "fold=0",
            "trainer.max_epochs=2",
            "data.batch_size=8",
            f"paths.data_dir={tiny_mnist}",
            f"hydra.run.dir={tmp_path}",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    terminal = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    saved = (tmp_path / "train.log").read_text(encoding="utf-8")
    assert "\x1b" not in saved and "epoch=0 step=" not in saved
    for marker in (
        "Total",
        "Fold 0 | Epoch 01/02",
        "Fold 0 | Epoch 02/02",
        "Best checkpoint:",
        "OOF |",
    ):
        lines = [line for line in terminal.splitlines() if marker in line]
        assert len(lines) == 1 and saved.splitlines().count(lines[0]) == 1
