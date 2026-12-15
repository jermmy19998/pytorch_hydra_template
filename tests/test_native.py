"""Regression tests for the native runtime without external services."""

import csv
import json
from importlib.util import find_spec

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from source.engine.callbacks import EarlyStopping, ModelCheckpoint
from source.engine.loggers import CSVLogger
from source.engine.metrics import compute_scores, epoch_metrics
from source.train import train
from source.utils.logging import record_metrics


def test_patience_counts_checks():
    stop = EarlyStopping("acc", mode="max", patience=2, min_delta=0.01)
    assert not stop.check({"acc": 0.7})
    assert not stop.check({"acc": 0.705})
    assert stop.check({"acc": 0.69})
    assert not stop.check({"acc": 0.8})
    assert stop.wait == 0
    assert stop.check({"acc": float("nan")})


def test_top_k_last_and_best(tmp_path):
    cb = ModelCheckpoint(
        dirpath=str(tmp_path),
        monitor="loss",
        save_last=True,
        save_top_k=2,
        auto_insert_metric_name=False,
    )
    for i, loss in enumerate([1.0, 0.2, 0.3, 0.9]):
        cb.save(
            epoch=i, step=i, metrics={"loss": loss}, make_state=lambda _, epoch=i: {"epoch": epoch}
        )
    assert len(cb.scores) == 2
    assert cb.best_model_path == str(tmp_path / "best.ckpt")
    assert {p.name for p in tmp_path.glob("*.ckpt")} == {
        "best.ckpt",
        "last.ckpt",
        "ranked_001_1.ckpt",
        "ranked_002_2.ckpt",
    }
    assert json.loads((tmp_path / "best.json").read_text())["score"] == 0.2
    assert torch.load(cb.best_model_path, weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "last.ckpt", weights_only=True)["epoch"] == 3


def test_weighted_metrics_and_csv(tmp_path):
    logger = CSVLogger(tmp_path)
    loss_mean, scores = epoch_metrics("cpu", None)
    for loss, preds in [(1.0, [0, 0, 1]), (3.0, [1])]:
        loss_mean.update(torch.tensor(loss).expand(len(preds)))
        scores.update(torch.tensor(preds), torch.zeros(len(preds), dtype=torch.long))
    record_metrics("val", compute_scores(loss_mean, scores), epoch=0, step=1, loggers=[logger])
    logger.close()
    with (tmp_path / "csv" / "metrics.csv").open() as f:
        row = next(csv.DictReader(f))
    assert float(row["val/loss"]) == 1.5
    assert float(row["val/acc"]) == 0.5


@pytest.mark.slow
def test_resume_matches_two_continuous_epochs(cfg_train, tmp_path, tiny_mnist):
    cfg_train.data.data_dir = str(tiny_mnist)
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
    cfg_train.ckpt_path = str(tmp_path / "resume" / "fold_0/checkpoints" / "last.ckpt")
    cfg_train.trainer.max_epochs = 2
    cfg_train.paths.output_dir = str(tmp_path / "continued")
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
    cfg_train.data.batch_size = 6
    cfg_train.trainer.limit_train_batches = 4
    cfg_train.trainer.limit_val_batches = 1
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
    assert {"val/acc_best", "train/loss", "oof/acc"} <= metrics.keys()


def test_validation_predictions():
    from source.engine import predict_one_epoch, valid_one_epoch

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2))
    loader = [(torch.eye(2), torch.tensor([1, 0]))]
    loss = torch.nn.CrossEntropyLoss()
    expected = valid_one_epoch(model, loader, loss, "cpu")
    scores, predictions, targets = valid_one_epoch(
        model, loader, loss, "cpu", return_predictions=True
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
    cfg_train.data.batch_size = 8
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "source.engine.loggers.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    for seed in (0, 42):
        cfg_train.seed = seed
        folder = tmp_path / cfg_train.run_id
        cfg_train.paths.output_dir = str(folder)
        metrics, objects = train(cfg_train)
        folder = folder / "fold_0"
        report = json.loads((folder / "run.json").read_text())
        params = yaml.safe_load((folder / "csv/hparams.yaml").read_text())
        assert report["run_name"] == params["run_name"] == folder.parent.name + "_fold0"
        assert report["best_model_path"] == objects["best_model_path"]
        assert report["best_score"] == pytest.approx(metrics["val/acc"].item())
        saved = torch.load(report["best_model_path"], weights_only=True, map_location="cpu")
        directory = folder / "checkpoints"
        assert (directory / "epoch_000.ckpt").is_file()
        info = json.loads((directory / "best.json").read_text())
        assert info["epoch"] == saved["epoch"]
        assert info["score"] == report["best_score"] == info["metrics"]["val/acc"]
        assert info["loss"] == info["metrics"]["val/loss"]
        assert "train/loss" in info["metrics"]
        assert saved["run"]["seed"] == seed
        assert saved["run"]["run_name"] == folder.parent.name + "_fold0"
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
    assert len(list(tmp_path.glob("*/fold_0/run.json"))) == 2


def test_local_snapshot_tracks_edits_without_repository(tmp_path, monkeypatch):
    import hashlib
    from zipfile import ZipFile

    from source.utils import snapshot

    monkeypatch.setattr(snapshot, "ROOT", tmp_path)
    source = tmp_path / "source/model.py"
    source.parent.mkdir()
    cfg = OmegaConf.create(
        {
            "paths": {"output_dir": str(tmp_path)},
            "trainer": {},
            "data": {},
            "model": {},
            "metric": {"meter": {}, "monitor": "val/loss"},
        }
    )
    snapshots = []
    for content in (b"width = 32\n", b"width = 64\n"):
        source.write_bytes(content)
        snapshots.append(snapshot.save_snapshot(cfg, None, torch.device("cpu")))
    assert snapshots[0]["snapshot_id"] != snapshots[1]["snapshot_id"]
    for run, expected in zip(snapshots, (b"width = 32\n", b"width = 64\n"), strict=True):
        with ZipFile(run["snapshot_path"]) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            assert "git_commit" not in manifest
            assert archive.read("source/model.py") == expected
            assert manifest["files"]["source/model.py"] == hashlib.sha256(expected).hexdigest()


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


def test_accumulation_matches_sample_weighted_updates():
    from copy import deepcopy

    from source.engine import train_one_epoch

    model = torch.nn.Linear(2, 2)
    reference = deepcopy(model)
    x, y = torch.randn(6, 2), torch.randint(2, (6,))
    updates = []
    for net, pieces, accumulation in ((model, [3, 1, 2], 2), (reference, [4, 2], 1)):
        batches = list(zip(x.split(pieces), y.split(pieces), strict=True))
        train_one_epoch(
            net,
            batches,
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(net.parameters(), lr=0.1),
            "cpu",
            accumulate_grad_batches=accumulation,
            on_update=lambda: updates.append(1),
        )
    assert len(updates) == 4
    for left, right in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(left, right)
    with pytest.raises(FloatingPointError):
        train_one_epoch(
            model,
            [(x * float("nan"), y)],
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=0.1),
            "cpu",
        )


def test_mid_epoch_best_and_unvalidated_last(cfg_train, tiny_mnist, tmp_path, monkeypatch):
    from source import engine

    HydraConfig().set_config(cfg_train)
    cfg_train.data.data_dir = str(tiny_mnist)
    cfg_train.data.batch_size = 8
    cfg_train.fold = [0]
    cfg_train.oof = False
    cfg_train.trainer.limit_train_batches = 1.0
    cfg_train.trainer.val_check_interval = 1
    cfg_train.trainer.max_epochs = 3
    cfg_train.trainer.check_val_every_n_epoch = 2
    cfg_train.callbacks.model_checkpoint.keep_last_n = 2
    scores = iter([0.1, 0.9, 0.2])
    expected = []

    def validate(net, *args, **kwargs):
        expected.append(next(net.parameters()).detach().clone())
        return {"loss": 1.0, "acc": next(scores)}

    monkeypatch.setattr(engine, "valid_one_epoch", validate)
    metrics, objects = train(cfg_train)
    directory = tmp_path / "fold_0/checkpoints"
    assert {p.name for p in directory.iterdir()} == {
        "best.ckpt",
        "best.json",
        "last.ckpt",
        "epoch_001.ckpt",
        "epoch_002.ckpt",
    }
    best = torch.load(objects["best_model_path"], weights_only=True)
    last = torch.load(directory / "last.ckpt", weights_only=True)
    info = json.loads((directory / "best.json").read_text())
    assert info["mid_epoch"] and info["epoch"] == 1 and info["epoch_number"] == 2
    assert info["score"] == 0.9 and info["loss"] == 1.0 and info["global_step"] == 5
    assert "train/loss" not in info["metrics"]
    assert best["mid_epoch"] and best["global_step"] == 5
    torch.testing.assert_close(next(iter(best["state_dict"].values())), expected[1])
    assert last["epoch"] == 2 and last["global_step"] == 9
    assert last["best_score"] == pytest.approx(metrics["val/acc_best"].item())
    from source.inference import resolve_checkpoints

    assert resolve_checkpoints(OmegaConf.create({"cv_dir": str(tmp_path)}))[0] == [
        directory / "best.ckpt"
    ]


@pytest.mark.parametrize("method", ["ema", "swa"])
def test_average_resume(cfg_train, tiny_mnist, tmp_path, method):
    HydraConfig().set_config(cfg_train)
    cfg_train.data.data_dir = str(tiny_mnist)
    cfg_train.data.batch_size = 8
    cfg_train.fold = [0]
    cfg_train.trainer.limit_train_batches = 1.0
    cfg_train.trainer.accumulate_grad_batches = 2
    cfg_train[method] = True
    cfg_train.trainer.max_epochs = 2
    _, full = train(cfg_train)
    assert full["global_step"] == 4

    def load(folder):
        return torch.load(folder / "fold_0/checkpoints/last.ckpt", weights_only=True)

    full_state = load(tmp_path)
    cfg_train.paths.output_dir = str(tmp_path / "first")
    cfg_train.trainer.max_epochs = 1
    train(cfg_train)
    cfg_train.paths.output_dir = str(tmp_path / "second")
    cfg_train.ckpt_path = str(tmp_path / "first/fold_0/checkpoints/last.ckpt")
    cfg_train.trainer.max_epochs = 2
    train(cfg_train)
    resumed = load(tmp_path / "second")
    for key in ("state_dict", "raw_model", "average"):
        torch.testing.assert_close(full_state[key], resumed[key], rtol=0, atol=0)
    assert resumed["average"]["n_averaged"] == (5 if method == "ema" else 2)
    cfg_train.paths.output_dir = str(tmp_path / "incompatible")
    cfg_train.data.batch_size = 4
    with pytest.raises(ValueError, match="Resume settings differ"):
        train(cfg_train)


def test_native_warmup_per_update():
    from configs import PRESETS
    from source.engine.scheduler import build_scheduler, step_scheduler

    optimizer = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    config = OmegaConf.create(PRESETS["groups"]["scheduler"]["cosine"])
    config.update(T_max=3, warmup_epochs=1, warmup_lr=0.01, interval="step")
    scheduler = build_scheduler(config, optimizer, updates_per_epoch=2)
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
    for step, expected in enumerate([0.055, 0.1, 0.08535534, 0.05, 0.01464466, 0.0, 0.0]):
        optimizer.step()
        step_scheduler(scheduler, config, {}, False, step)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)


def test_native_plateau_warmup_and_validation():
    from configs import PRESETS
    from source.engine.scheduler import build_scheduler, step_scheduler

    optimizer = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    config = OmegaConf.create(PRESETS["groups"]["scheduler"]["plateau"])
    config.update(warmup_epochs=2, warmup_lr=0.0, patience=0)
    scheduler = build_scheduler(config, optimizer)
    assert isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert optimizer.param_groups[0]["lr"] == 0
    for epoch, expected in enumerate([0.05, 0.1, 0.1, 0.1, 0.01]):
        optimizer.step()
        step_scheduler(scheduler, config, {"val/loss": 1.0}, epoch != 3, epoch)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "period,keep,expected",
    [(None, None, []), (1, None, [0, 1, 2, 3, 4]), (2, None, [1, 3]), (2, 1, [3])],
)
def test_checkpoint_period_and_retention(tmp_path, period, keep, expected):
    checkpoint = ModelCheckpoint(
        dirpath=str(tmp_path),
        filename="best",
        monitor="loss",
        save_last=True,
        every_n_epochs=period,
        keep_last_n=keep,
    )
    for epoch in range(5):
        checkpoint.save(
            epoch=epoch,
            step=epoch,
            metrics={"loss": epoch},
            make_state=lambda _, e=epoch: {"epoch": e},
        )
    assert {p.name for p in tmp_path.glob("*.ckpt")} == {
        "best.ckpt",
        "last.ckpt",
        *(f"epoch_{i:03}.ckpt" for i in expected),
    }
    assert torch.load(tmp_path / "best.ckpt", weights_only=True)["epoch"] == 0
    assert torch.load(tmp_path / "last.ckpt", weights_only=True)["epoch"] == 4


@pytest.mark.parametrize("seed", [0, 42, -1, 2**32 + 7])
def test_seed_matches_original_streams(seed):
    import random

    import numpy as np

    from source.utils.runtime import seed_everything

    seed_everything(seed)
    assert random.random() == random.Random(seed).random()
    assert np.random.random() == np.random.RandomState(seed % 2**32).random()
    expected = torch.rand(4, generator=torch.Generator().manual_seed(seed))
    assert torch.equal(torch.rand(4), expected)


def test_volume_metrics_with_missing_classes():
    import math

    from source.engine.aggregation import volume_metrics

    scores = volume_metrics({1: {"target": 2, "probs": [0.8, 0.2, 0.0]}})
    assert scores == pytest.approx({"volume_acc": 0.0, "volume_loss": -math.log(1e-15)})


def test_custom_labels_and_hydra_loss_metrics(cfg_train, tmp_path, monkeypatch, capsys):
    from PIL import Image

    from source.dataset.dataset import FoldDataset
    from source.engine import engine

    # A new label schema, criterion, metric and model output without a task registry.
    manifest = tmp_path / "samples.csv"
    rows = ["filepath,fold,grade"]
    for i in range(8):
        Image.new("L", (28, 28), 30 * i).save(tmp_path / f"{i}.png")
        rows.append(f"{i}.png,{i // 4},{'high' if i % 2 else 'low'}")
    manifest.write_text("\n".join(rows) + "\n")
    cfg_train.data.fold_csv = str(manifest)
    cfg_train.loss = OmegaConf.create({"_target_": "torch.nn.MultiMarginLoss"})
    cfg_train.metric.metrics = OmegaConf.create(
        {
            "f1": {"_target_": "torchmetrics.classification.MulticlassF1Score", "num_classes": 2},
            "acc": {
                "_target_": "torchmetrics.classification.MulticlassAccuracy",
                "average": "micro",
            },
        }
    )
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "source.engine.loggers.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    cfg_train.metric.monitor = "val/f1"
    HydraConfig().set_config(cfg_train)
    monkeypatch.setattr(FoldDataset, "target", lambda self, row: int(row["grade"] == "high"))
    monkeypatch.setattr(engine, "model_output", lambda model, x: model(x)[:, :2])
    scores, objects = train(cfg_train)
    assert isinstance(objects["criterion"], torch.nn.MultiMarginLoss)
    assert {"train/f1", "val/f1", "oof/f1"} <= scores.keys()
    with (tmp_path / "oof.csv").open() as stream:
        held = list(csv.DictReader(stream))
    assert [row["target"] for row in held] == ["0", "1", "0", "1"]
    assert "prob_1" in held[0] and "prob_2" not in held[0]
    report = json.loads((tmp_path / "fold_0/checkpoints/best.json").read_text())
    assert report["monitor"] == "val/f1"
    assert report["score"] == pytest.approx(float(scores["oof/f1"]))

    assert report["loss"] == report["metrics"]["val/loss"]
    assert "val/acc" in report["metrics"]
    printed = capsys.readouterr().out
    assert "f1=" in printed and "loss=" in printed
    with (tmp_path / "fold_0/csv/metrics.csv").open() as stream:
        fields = csv.DictReader(stream).fieldnames
    assert {"train/loss", "val/f1", "oof/f1"} <= set(fields)


def test_reject_checkpoint_path_escape(tmp_path):
    from source.engine.callbacks import ModelCheckpoint

    checkpoint = ModelCheckpoint(filename="../outside")
    with pytest.raises(ValueError, match="single filename"):
        checkpoint._ranked_path(tmp_path, 0, 1, {})


def test_redact_config():
    from source.utils.logging import redact

    cfg = {"logger": [{"api_key": "secret", "tokens_per_batch": 32}], "seed": 42}
    assert redact(cfg)["logger"][0]["api_key"] == "[redacted]"
    assert cfg["logger"][0]["api_key"] == "secret"
