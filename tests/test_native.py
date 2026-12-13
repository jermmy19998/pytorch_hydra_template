"""Regression tests for the native runtime without external services."""

import csv
from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from src.engine.callbacks import EarlyStopping, ModelCheckpoint
from src.engine.loggers import CSVLogger, TensorBoardLogger
from src.engine.trainer import Trainer
from src.train import train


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
    trainer = SimpleNamespace(state_dict=lambda _: {"epoch": trainer.current_epoch})
    for i, loss in enumerate([1.0, 0.2, 0.3, 0.9]):
        trainer.current_epoch = trainer.global_step = i
        trainer.callback_metrics = {"loss": loss}
        cb.save(trainer)
    assert len(list(tmp_path.glob("*.ckpt"))) == 3
    assert torch.load(cb.best_model_path, weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "last.ckpt", weights_only=True)["epoch"] == 3


def test_weighted_metrics_and_csv(tmp_path):
    logger = CSVLogger(tmp_path)
    trainer = Trainer(logger=[logger])
    totals = torch.zeros(3)
    for loss, preds in [(1.0, [0, 0, 1]), (3.0, [1])]:
        trainer._accumulate(
            totals, torch.tensor(loss), torch.tensor(preds), torch.zeros(len(preds))
        )
    trainer._record("val", totals)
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
def test_resume_matches_two_continuous_epochs(cfg_train, tmp_path):
    HydraConfig().set_config(cfg_train)
    cfg_train.test = False
    cfg_train.trainer.max_epochs = 2
    cfg_train.trainer.limit_train_batches = 2
    cfg_train.trainer.limit_val_batches = 1
    _, full = train(cfg_train)
    cfg_train.paths.output_dir = str(tmp_path / "resume")
    cfg_train.trainer.max_epochs = 1
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "src.engine.loggers.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    train(cfg_train)
    cfg_train.ckpt_path = str(tmp_path / "resume" / "checkpoints" / "last.ckpt")
    cfg_train.trainer.max_epochs = 2
    _, resumed = train(cfg_train)
    assert resumed["trainer"].global_step == full["trainer"].global_step == 4
    assert resumed["trainer"].scheduler.state_dict() == full["trainer"].scheduler.state_dict()
    for k, v in full["model"].state_dict().items():
        torch.testing.assert_close(v, resumed["model"].state_dict()[k], rtol=0, atol=0)
