"""Regression tests for the native runtime without external services."""

import csv
import json
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch
from grayai.callbacks import CSVLogger, EarlyStopping, SaveCheckpoint, SwanLabLogger, WandBLogger
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from source.engine import train_one_epoch, valid_one_epoch
from source.engine.callbacks import build_checkpoint, build_early_stopping, save_checkpoint
from source.engine.checkpoint import _load_checkpoint, resume_file
from source.train import train
from source.utils.logging import log_csv, record_metrics


def test_patience_counts_checks(cfg_train):
    options = cfg_train.callbacks.early_stopping
    options.patience, options.min_delta = 2, 0.01
    stop = build_early_stopping(options)
    assert isinstance(stop, EarlyStopping)
    assert not stop.step(0.7)
    assert not stop.step(0.705)
    restored = build_early_stopping(options)
    restored.load_state_dict(stop.state_dict())
    assert restored.step(0.69)
    assert options.patience == 2


def checkpoint_files(tmp_path, extension="ckpt", **kwargs):
    from configs import CONFIG_DIR

    options = OmegaConf.load(CONFIG_DIR / "callbacks/callbacks.yaml").model_checkpoint
    options.update(dirpath=str(tmp_path), mode="min", extension=extension, every_n_epochs=None)
    options.update(kwargs)
    saver = build_checkpoint(options)
    run = {"output_dir": str(tmp_path)}

    def save(epoch, step, loss, weight, *, mid_epoch=False):
        model = torch.nn.Linear(1, 1)
        model.weight.data.fill_(weight)
        state = {"weights": {"model": model}, "run": run}
        save_checkpoint(saver, options, state, {"loss": loss}, epoch, step, mid_epoch=mid_epoch)

    return save, run, saver


def test_grayai_saves_directly_and_keeps_best_resume_state(tmp_path, monkeypatch):
    write, _, saver = checkpoint_files(tmp_path, monitor="loss", save_last=True)
    directories = []
    original = SaveCheckpoint.save

    def save(saver, *args, **kwargs):
        directories.append(saver.directory)
        return original(saver, *args, **kwargs)

    monkeypatch.setattr(SaveCheckpoint, "save", save)
    for epoch, loss in enumerate([0.3, 0.6]):
        write(epoch, epoch, loss, epoch)
    assert directories == [tmp_path, tmp_path]
    best = _load_checkpoint(tmp_path / "best.ckpt", resume=True)
    last = _load_checkpoint(tmp_path / "last.ckpt", resume=True)
    assert best["epoch"] == 0 and last["epoch"] == 1
    assert best["saver"] == last["saver"] == saver.state_dict()


def test_mid_epoch_keeps_previous_resume_point(tmp_path):
    write, _, _ = checkpoint_files(tmp_path, monitor="loss")
    write(0, 1, 0.5, 1)
    write(1, 2, 0.3, 2, mid_epoch=True)
    last = _load_checkpoint(tmp_path / "last.ckpt", resume=True)
    assert last["epoch"] == 0 and last["saver"]["best_score"] == 0.5
    assert _load_checkpoint(tmp_path / "best.ckpt")["score"] == 0.3
    assert not (tmp_path / "best.ckpt.resume").exists()


def test_top_k_last_and_best(tmp_path):
    write, run, _ = checkpoint_files(
        tmp_path,
        monitor="loss",
        save_last=True,
        save_top_k=2,
        auto_insert_metric_name=False,
    )
    for i, loss in enumerate([1.0, 0.2, 0.3, 0.9]):
        write(i, i, loss, i)
    assert len(run["ranked"]) == 2
    assert run["best_model_path"] == str(tmp_path / "best.ckpt")
    assert {p.name for p in tmp_path.glob("*.ckpt")} == {
        "best.ckpt",
        "last.ckpt",
        "ranked_001_1.ckpt",
        "ranked_002_2.ckpt",
    }
    assert json.loads((tmp_path / "best.json").read_text())["score"] == 0.2
    assert torch.load(run["best_model_path"], weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "last.ckpt", weights_only=True)["epoch"] == 3


def test_weighted_metrics_and_csv(tmp_path):
    logger = CSVLogger(tmp_path / "csv/metrics.csv")
    loader = [
        (torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 0, 0])),
        (torch.tensor([[0.0, 3.0]]), torch.tensor([0])),
    ]
    model = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.eye_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    def criterion(logits, targets):
        return logits.max()

    valid = valid_one_epoch(model, loader, criterion, "cpu")
    trained = train_one_epoch(model, loader, criterion, optimizer, "cpu")
    for scores, loss, logits, targets in (valid, trained):
        assert scores == {"acc": 0.5}
        assert loss == 1.5
        assert not logits.requires_grad
        torch.testing.assert_close(logits, torch.cat([x for x, _ in loader]))
        torch.testing.assert_close(targets, torch.cat([y for _, y in loader]))
    log_csv(logger, "", 1, {"epoch": 0, "val/loss": loss, "val/acc": scores["acc"]})
    with (tmp_path / "csv" / "metrics.csv").open() as f:
        row = next(csv.DictReader(f))
    assert float(row["val/loss"]) == 1.5
    assert float(row["val/acc"]) == 0.5


@pytest.mark.slow
def test_resume_matches_two_continuous_epochs(cfg_train, tmp_path, tiny_mnist):
    cfg_train.data.data_dir = str(tiny_mnist)
    cfg_train.training.batch_size = 16
    cfg_train.training.num_workers = 2
    cfg_train.transforms.train.transforms[0].p = 0.5
    HydraConfig().set_config(cfg_train)
    cfg_train.training.epochs = 2
    cfg_train.trainer.limit_train_batches = 2
    cfg_train.trainer.limit_val_batches = 1
    _, full = train(cfg_train)
    cfg_train.paths.output_dir = str(tmp_path / "resume")
    cfg_train.training.epochs = 1
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "grayai.callbacks.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    train(cfg_train)
    cfg_train.ckpt_path = str(tmp_path / "resume" / "fold_0/checkpoints" / "last.ckpt")
    cfg_train.training.epochs = 2
    cfg_train.paths.output_dir = str(tmp_path / "continued")
    _, resumed = train(cfg_train)
    assert resumed["global_step"] == full["global_step"] == 4
    assert resumed["scheduler"].state_dict() == full["scheduler"].state_dict()
    for k, v in full["model"].state_dict().items():
        torch.testing.assert_close(v, resumed["model"].state_dict()[k], rtol=0, atol=0)


def test_epoch_functions_with_plain_pytorch():
    model = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.zeros_(model.weight)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = [(torch.eye(2), torch.tensor([0, 1]))]
    before, initial_loss, initial_logits, _ = valid_one_epoch(model, loader, criterion, "cpu")
    scores, loss, logits, _ = train_one_epoch(model, loader, criterion, optimizer, "cpu")
    assert model.training and scores == before and loss == initial_loss
    torch.testing.assert_close(logits, initial_logits)
    weights = model.weight.detach().clone()
    after, final_loss, _, _ = valid_one_epoch(model, loader, criterion, "cpu")
    assert not model.training and final_loss < initial_loss
    assert after["acc"] == 1.0
    torch.testing.assert_close(weights, model.weight)


@pytest.mark.skipif(find_spec("swanlab") is None, reason="optional SwanLab SDK")
def test_swanlab_offline(cfg_train, tmp_path):
    from contextlib import ExitStack

    from configs import CONFIG_DIR
    from source.utils.logging import open_loggers, run_metadata

    HydraConfig().set_config(cfg_train)
    options = OmegaConf.load(CONFIG_DIR / "logger/logger.yaml")
    cfg_train.logger = {"csv": options.csv, "swanlab": options.swanlab}
    run = run_metadata(cfg_train)
    with ExitStack() as stack:
        loggers = open_loggers(cfg_train, torch.nn.Linear(2, 2), run, stack)
        assert isinstance(loggers[1], SwanLabLogger)
        assert loggers[1].run.name == run["run_name"]
        for stage in ("train", "val", "oof"):
            record_metrics(stage, {"acc": 0.75}, epoch=0, step=1, loggers=loggers)
    assert len(list(tmp_path.glob("swanlog/run-*/files/config.yaml"))) == 1
    assert list(tmp_path.glob("swanlog/run-*/*.swanlab"))
    with (tmp_path / "csv/metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["epoch"] for row in rows] == ["0", "0", "0"]
    for row, stage in zip(rows, ("train", "val", "oof"), strict=True):
        assert row[stage + "/acc"] == "0.75"
        assert row["step"] == "1"


def test_wandb_tracker_offline(cfg_train, tmp_path, monkeypatch):
    import sys
    from contextlib import ExitStack
    from unittest.mock import MagicMock

    from configs import CONFIG_DIR
    from source.utils.logging import open_loggers, run_metadata

    HydraConfig().set_config(cfg_train)
    options = OmegaConf.load(CONFIG_DIR / "logger/logger.yaml")
    cfg_train.logger = {"wandb": options.wandb}
    cfg_train.logger.wandb.offline = True
    cfg_train.logger.wandb.id = "resume-id"
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    with ExitStack() as stack:
        loggers = open_loggers(cfg_train, torch.nn.Linear(2, 2), run_metadata(cfg_train), stack)
        assert isinstance(loggers[0], WandBLogger)
        record_metrics("val", {"acc": 0.75}, epoch=0, step=2, loggers=loggers)
    kwargs = sdk.init.call_args.kwargs
    assert kwargs["project"] == cfg_train.project_name
    assert kwargs["dir"] == str(tmp_path) and kwargs["mode"] == "offline"
    assert kwargs["resume"] == "allow" and kwargs["id"] == "resume-id"
    assert kwargs["config"]["fold"] == cfg_train.training.fold
    sdk.init.return_value.log.assert_called_once_with(
        {"trainer/global_step": 2, "epoch": 0, "val/acc": 0.75}, step=None
    )
    sdk.init.return_value.finish.assert_called_once()


@pytest.mark.parametrize("stop_mid_epoch", [True, False])
def test_validation_schedule(cfg_train, tiny_mnist, monkeypatch, stop_mid_epoch):
    """One validation path handles mid-epoch checks, epoch ends and the final test."""
    from omegaconf import open_dict

    from source import engine

    HydraConfig().set_config(cfg_train)
    cfg_train.data.data_dir = str(tiny_mnist)
    cfg_train.training.batch_size = 6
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
    from source.engine import predict_one_epoch

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2))
    loader = [(torch.eye(2), torch.tensor([1, 0]))]
    loss = torch.nn.CrossEntropyLoss()
    scores, mean_loss, logits, targets = valid_one_epoch(model, loader, loss, "cpu", metrics={})
    assert scores == {}
    torch.testing.assert_close(logits, model(loader[0][0]))
    assert mean_loss == pytest.approx(loss(logits, targets).item())
    torch.testing.assert_close(targets, loader[0][1])
    torch.testing.assert_close(logits.softmax(1), predict_one_epoch(model, loader, "cpu"))


@pytest.mark.parametrize("kind", ["dict", "tuple"])
def test_structured_classification_outputs(kind):
    from source.engine import predict_one_epoch

    model = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.eye_(model.weight)

    def structured(module, inputs, logits):
        if kind == "dict":
            return {"features": inputs[0], "logits": logits}
        return logits, inputs[0]

    model.register_forward_hook(structured)
    loader = [(torch.eye(2), torch.tensor([0, 1]))]
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    scores, loss, logits, _ = train_one_epoch(model, loader, criterion, optimizer, "cpu")
    valid, val_loss, val_logits, _ = valid_one_epoch(model, loader, criterion, "cpu")
    assert scores == valid and valid["acc"] == 1 and loss == val_loss
    torch.testing.assert_close(logits, torch.eye(2))
    torch.testing.assert_close(val_logits, logits)
    torch.testing.assert_close(predict_one_epoch(model, loader, "cpu"), logits.softmax(1))


def test_custom_metric_monitor(cfg_train, tmp_path, monkeypatch, capsys):
    from source import engine

    HydraConfig().set_config(cfg_train)
    cfg_train.metric = {
        "monitor": "val/head/quality",
        "mode": "max",
        "quality": {"_target_": "torchmetrics.classification.MulticlassAccuracy"},
    }
    cfg_train.logger = {
        "csv": {"_target_": "grayai.callbacks.CSVLogger", "save_dir": "${paths.output_dir}"}
    }
    cfg_train.training.epochs = 3
    cfg_train.callbacks.early_stopping.patience = 1
    cfg_train.callbacks.model_checkpoint.filename = "{val/head/quality:.2f}"
    cfg_train.callbacks.model_checkpoint.auto_insert_metric_name = True
    cfg_train.scheduler.monitor = cfg_train.metric.monitor
    cfg_train.scheduler.mode = "max"
    original = engine.valid_one_epoch

    def validate(*args, **kwargs):
        result = original(*args, **kwargs)
        scores = result[0]
        scores["head/quality"] = 0.75
        scores["head/count"] = 7
        return result

    monkeypatch.setattr(engine, "valid_one_epoch", validate)
    scores, objects = train(cfg_train)
    assert objects["global_step"] == 2
    assert scores["val/head/quality_best"] == scores["oof/head/quality"] == 0.75
    assert scores["val/head/count"] == 7
    assert "val/acc" not in scores
    folder = tmp_path / "fold_0"
    report = json.loads((folder / "run.json").read_text())
    assert report["metric_targets"] == {"quality": cfg_train.metric.quality._target_}
    assert report["monitor"] == "val/head/quality" and report["best_score"] == 0.75
    assert (folder / "checkpoints/val_head_quality=0.75.ckpt").exists()
    assert "head/quality=0.7500" in capsys.readouterr().out
    with (folder / "csv/metrics.csv").open() as stream:
        assert any(row["val/head/quality"] == "0.75" for row in csv.DictReader(stream))
    assert json.loads((tmp_path / "cv_summary.json").read_text())["mean_score"] == 0.75


def test_task_prediction_structure_is_preserved(monkeypatch):
    from source.engine import engine

    def predictions(logits):
        return {"values": logits, "aux": (logits[:, 0], logits[:, 1])}

    monkeypatch.setattr(engine, "predictions_from_logits", predictions)
    loader = [(torch.eye(2), torch.tensor([0, 1])), (torch.ones(1, 2), torch.tensor([0]))]
    model = torch.nn.Identity()
    scores, _, logits, labels = valid_one_epoch(model, loader, torch.nn.CrossEntropyLoss(), "cpu")
    torch.testing.assert_close(logits, torch.cat([x for x, _ in loader]))
    torch.testing.assert_close(engine.predict_one_epoch(model, loader, "cpu"), predictions(logits))
    assert labels.tolist() == [0, 1, 0]
    assert scores["acc"] == 1


def test_csv_custom_metrics(tmp_path):
    logger = CSVLogger(tmp_path / "csv/metrics.csv")
    log_csv(logger, "", 1, {"epoch": 0, "train/loss": 0.2})
    log_csv(logger, "", 1, {"epoch": 0, "val/dice": 0.9})
    with (tmp_path / "csv/metrics.csv").open() as f:
        first, second = csv.DictReader(f)
    assert first["train/loss"] == "0.2" and second["val/dice"] == "0.9"


def test_run_identity_and_best_checkpoint(cfg_train, tmp_path, tiny_mnist):
    import json

    HydraConfig().set_config(cfg_train)
    cfg_train.data.data_dir = str(tiny_mnist)
    cfg_train.training.batch_size = 8
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "grayai.callbacks.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    for seed in (0, 42):
        cfg_train.training.seed = seed
        folder = tmp_path / cfg_train.run_id
        cfg_train.paths.output_dir = str(folder)
        metrics, objects = train(cfg_train)
        folder = folder / "fold_0"
        report = json.loads((folder / "run.json").read_text())
        params = OmegaConf.load(folder / "csv/hparams.yaml")
        assert report["run_name"] == params["run_name"] == folder.parent.name + "_fold0"
        assert report["best_model_path"] == objects["best_model_path"]
        assert report["best_score"] == pytest.approx(metrics["val/acc"].item())
        saved = _load_checkpoint(report["best_model_path"], resume=True)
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
        snapshot = Path(report["snapshot_path"])
        assert OmegaConf.load(snapshot / "resolved.yaml").training.seed == seed
        replay = OmegaConf.load(snapshot / "configs/replay.yaml")
        assert replay.training.fold == [0] and replay.training.seed == seed
        for path in (
            "source/engine/loss.py",
            "source/engine/metrics.py",
            "source/models/model.py",
            "configs/train.yaml",
        ):
            assert (snapshot / path).is_file()
        manifest = json.loads((snapshot / "manifest.json").read_text())
        assert manifest["data_sha256"] == report["data_sha256"]
    assert len(list(tmp_path.glob("*/fold_0/run.json"))) == 2


def test_local_snapshot_tracks_edits_without_repository(tmp_path, monkeypatch, caplog, cfg_train):
    import hashlib

    from source.utils.logging import save_snapshot

    HydraConfig().set_config(cfg_train)
    monkeypatch.setattr("configs.PROJECT_ROOT", tmp_path)
    source = tmp_path / "source/model.py"
    source.parent.mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/train.yaml").write_text("training: {}")
    (tmp_path / "pyproject.toml").write_text("[project]")
    (tmp_path / "fold.csv").write_text("sample_id,fold\n0,A\n")
    (tmp_path / "data/private.txt").write_text("private")
    (tmp_path / "configs/replay.yaml").write_text("original: true")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/metrics.json").write_text("{}")
    caplog.set_level("INFO", logger="grayai.snapshot")
    snapshots = []
    for content in (b"width = 32\n", b"width = 64\n"):
        source.write_bytes(content)
        run = {"output_dir": str(tmp_path), "fold": "A", "data_sha256": "abc"}
        save_snapshot(cfg_train, run)
        snapshots.append(run)
        folder = Path(run["snapshot_path"])
        assert not (folder / "data").exists() and not (folder / "logs").exists()
        assert not (folder / "source/model.py").samefile(source)
        assert (tmp_path / "configs/replay.yaml").read_text() == "original: true"
        assert OmegaConf.load(folder / "configs/replay.yaml").training.fold == ["A"]
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["files"]["source/model.py"] == hashlib.sha256(content).hexdigest()
    assert sum("📷" in r.message for r in caplog.records) == 2
    assert [Path(run["snapshot_path"]).name for run in snapshots] == ["snapshot", "snapshot-2"]
    assert snapshots[0]["snapshot_id"] != snapshots[1]["snapshot_id"]
    assert (
        Path(snapshots[0]["snapshot_path"]) / "source/model.py"
    ).read_bytes() == b"width = 32\n"


def test_compact_progress(capsys):
    from grayai.callbacks import ProgressBar

    progress = ProgressBar(live=False)
    with progress.display(fold=0):
        progress.begin_epoch(0, 2, 0.001)
        assert list(progress.wrap(range(2), 2, "train")) == [0, 1]
        progress.record("train", {"loss": 0.123456})
        progress.record("val", {"acc": 0.9, "acc_best": 0.9})
        progress.end_epoch(2.1, True)
        progress.begin_epoch(1, 2, 0.0005)
        progress.record("train", {"loss": 0.1})
        progress.end_epoch(1.0, False)
        progress.record("oof", {"acc": 0.9})
    first, second, oof = capsys.readouterr().out.splitlines()
    assert first.startswith("Fold 0 | Epoch 01/02 | Train loss=0.1235 | Valid acc=0.9000 |")
    assert first.endswith(" | 🏆 Best")
    assert second.endswith("1.0s |")
    assert "Valid" not in second and "🏆" not in second
    assert oof == "📊 Fold 0 | OOF | acc=0.9000"


def test_training_log_matches_terminal(tmp_path, tiny_mnist):
    import re
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "source/train.py",
            "logger=[]",
            "fold=0",
            "epochs=2",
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
    tree = (tmp_path / "config_tree.log").read_text(encoding="utf-8").strip()
    assert "training" in tree and "batch_size: 8" in tree
    assert saved.count(tree) == 1
    assert "Validation" in terminal and "Total" in terminal
    for marker in (
        "Fold 0 | Epoch 01/02",
        "Fold 0 | Epoch 02/02",
        "Best checkpoint:",
        "OOF |",
    ):
        lines = [line for line in terminal.splitlines() if marker in line]
        assert len(lines) == 1 and saved.splitlines().count(lines[0]) == 1


@pytest.mark.parametrize("accelerated", [False, True])
def test_accumulation_matches_sample_weighted_updates(accelerated):
    from copy import deepcopy

    from source.engine import train_one_epoch

    model = torch.nn.Linear(2, 2)
    reference = deepcopy(model)
    x, y = torch.randn(6, 2), torch.randint(2, (6,))
    updates = []
    for net, pieces, accumulation in ((model, [3, 1, 2], 2), (reference, [4, 2], 1)):
        batches = list(zip(x.split(pieces), y.split(pieces), strict=True))
        optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
        accelerator = None
        if accelerated and net is model:
            from accelerate import Accelerator

            accelerator = Accelerator(cpu=True, gradient_accumulation_steps=accumulation)
            net, optimizer = accelerator.prepare(net, optimizer)
        train_one_epoch(
            net,
            batches,
            torch.nn.CrossEntropyLoss(),
            optimizer,
            "cpu",
            accelerator=accelerator,
            max_grad_norm=0.5,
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
    cfg_train.training.batch_size = 8
    cfg_train.training.fold = [0]
    cfg_train.oof = False
    cfg_train.trainer.limit_train_batches = 1.0
    cfg_train.trainer.val_check_interval = 1
    cfg_train.training.epochs = 3
    cfg_train.trainer.check_val_every_n_epoch = 2
    cfg_train.callbacks.model_checkpoint.keep_last_n = 2
    scores = iter([0.1, 0.9, 0.2])
    expected = []

    def validate(net, *args, **kwargs):
        expected.append(next(net.parameters()).detach().clone())
        return {"acc": next(scores)}, 1.0, None, None

    monkeypatch.setattr(engine, "valid_one_epoch", validate)
    metrics, objects = train(cfg_train)
    directory = tmp_path / "fold_0/checkpoints"
    assert {p.name for p in directory.iterdir() if p.suffix != ".resume"} == {
        "best.ckpt",
        "best.json",
        "last.ckpt",
        "epoch_001.ckpt",
        "epoch_002.ckpt",
    }
    best = _load_checkpoint(objects["best_model_path"])
    last = _load_checkpoint(directory / "last.ckpt", resume=True)
    assert {p.name for p in directory.glob("*.resume")} == {
        "last.ckpt.resume",
        "epoch_001.ckpt.resume",
        "epoch_002.ckpt.resume",
    }
    info = json.loads((directory / "best.json").read_text())
    assert info["mid_epoch"] and info["epoch"] == 1 and info["epoch_number"] == 2
    assert info["score"] == 0.9 and info["loss"] == 1.0 and info["global_step"] == 5
    assert "train/loss" not in info["metrics"]
    assert not resume_file(objects["best_model_path"]).exists()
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
    cfg_train.training.batch_size = 8
    cfg_train.training.fold = [0]
    cfg_train.trainer.limit_train_batches = 1.0
    cfg_train.trainer.accumulate_grad_batches = 2
    cfg_train.training[method] = True
    cfg_train.training.epochs = 2
    _, full = train(cfg_train)
    assert full["global_step"] == 4

    def load(folder):
        return _load_checkpoint(folder / "fold_0/checkpoints/last.ckpt", resume=True)

    full_state = load(tmp_path)
    cfg_train.paths.output_dir = str(tmp_path / "first")
    cfg_train.training.epochs = 1
    train(cfg_train)
    cfg_train.paths.output_dir = str(tmp_path / "second")
    cfg_train.ckpt_path = str(tmp_path / "first/fold_0/checkpoints/last.ckpt")
    cfg_train.training.epochs = 2
    train(cfg_train)
    resumed = load(tmp_path / "second")
    if method == "swa":
        assert full_state["average"].pop("scheduler") == resumed["average"]["scheduler"]
        assert resumed["average"]["scheduler"]["last_epoch"] == 2
        resumed["average"].pop("scheduler")
    for key in ("state_dict", "raw_model", "average"):
        torch.testing.assert_close(full_state[key], resumed[key], rtol=0, atol=0)
    if method == "ema":
        average = resumed["average"]
        assert average.get("model", average)["n_averaged"] == 5
    else:
        assert resumed["average"]["model"]["n_averaged"] == 2
        assert resumed["average"]["last_epoch"] == 1
    cfg_train.paths.output_dir = str(tmp_path / "incompatible")
    cfg_train.training.batch_size = 4
    with pytest.raises(ValueError, match="Resume settings differ"):
        train(cfg_train)


@pytest.mark.parametrize("extension", ["ckpt", "pt"])
def test_swa_delayed_start(cfg_train, tmp_path, extension):
    HydraConfig().set_config(cfg_train)
    cfg_train.training.update(epochs=3, swa=True, swa_start=2, swa_lr=0.0002, swa_anneal_epochs=1)
    cfg_train.callbacks.model_checkpoint.extension = extension
    cfg_train.snapshot = False
    train(cfg_train)
    folder = tmp_path / "fold_0/checkpoints"
    first = folder / f"epoch_000.{extension}"
    assert _load_checkpoint(first, resume=True)["average"]["model"] is None
    final = _load_checkpoint(folder / f"last.{extension}", resume=True)
    assert final["average"]["model"]["n_averaged"] == 2
    assert final["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.0002)
    cfg_train.paths.output_dir = str(tmp_path / "resumed")
    cfg_train.ckpt_path = str(first)
    train(cfg_train)
    resumed = _load_checkpoint(
        tmp_path / f"resumed/fold_0/checkpoints/last.{extension}", resume=True
    )
    assert final["average"].pop("scheduler") == resumed["average"].pop("scheduler")
    assert final["optimizer"].pop("param_groups") == resumed["optimizer"].pop("param_groups")
    for key in ("state_dict", "average", "optimizer"):
        torch.testing.assert_close(final[key], resumed[key], rtol=0, atol=0)


def test_timm_warmup_per_update():
    from timm.scheduler import CosineLRScheduler

    from configs import default_preset
    from source.engine.scheduler import build_scheduler

    optimizer = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    config = default_preset("scheduler")
    config.update(T_max=3, warmup_epochs=1, warmup_lr=0.01, interval="step")
    scheduler = build_scheduler(config, optimizer, updates_per_epoch=2)
    assert isinstance(scheduler, CosineLRScheduler)
    assert not scheduler.t_in_epochs and scheduler.warmup_t == 2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
    for step, expected in enumerate([0.055, 0.1, 0.08535534, 0.05, 0.01464466, 0.0, 0.0]):
        optimizer.step()
        scheduler.step_update(step + 1)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)


def test_timm_plateau_warmup_and_validation():
    from timm.scheduler import PlateauLRScheduler

    from configs import CONFIG_DIR
    from source.engine.scheduler import build_scheduler, step_scheduler

    optimizer = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    options = OmegaConf.load(CONFIG_DIR / "scheduler/scheduler.yaml")
    config = OmegaConf.merge(options._shared_, options.plateau)
    config.update(warmup_epochs=2, warmup_lr=0.0, patience=0)
    scheduler = build_scheduler(config, optimizer)
    assert isinstance(scheduler, PlateauLRScheduler)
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
    write, _, _ = checkpoint_files(
        tmp_path,
        filename="best",
        monitor="loss",
        save_last=True,
        every_n_epochs=period,
        keep_last_n=keep,
    )
    for epoch in range(5):
        write(epoch, epoch, epoch, epoch)
    assert {p.name for p in tmp_path.glob("*.ckpt")} == {
        "best.ckpt",
        "last.ckpt",
        *(f"epoch_{i:03}.ckpt" for i in expected),
    }
    assert torch.load(tmp_path / "best.ckpt", weights_only=True)["epoch"] == 0
    assert torch.load(tmp_path / "last.ckpt", weights_only=True)["epoch"] == 4


@pytest.mark.parametrize("seed", [None, 0, 42, 2**32 - 1])
def test_fold_seed(cfg_train, seed):
    from unittest.mock import patch

    from accelerate.utils import set_seed

    cfg_train.training.seed = seed
    HydraConfig().set_config(cfg_train)
    with patch("source.train.set_seed", wraps=set_seed) as seed_call:
        train(cfg_train)
    if seed is None:
        seed_call.assert_not_called()
    else:
        seed_call.assert_called_once_with(seed)


def test_custom_labels_and_hydra_loss_metrics(cfg_train, tmp_path, monkeypatch, capsys):
    from PIL import Image

    from source.dataset.dataset import FoldDataset
    from source.engine import engine

    # A new label schema, criterion and model output without a task registry.
    manifest = tmp_path / "samples.csv"
    rows = ["filepath,fold,grade"]
    for i in range(8):
        Image.new("L", (28, 28), 30 * i).save(tmp_path / f"{i}.png")
        rows.append(f"{i}.png,{i // 4},{'high' if i % 2 else 'low'}")
    manifest.write_text("\n".join(rows) + "\n")
    cfg_train.data.fold_csv = str(manifest)
    cfg_train.loss = OmegaConf.create({"_target_": "torch.nn.MultiMarginLoss"})
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "grayai.callbacks.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    HydraConfig().set_config(cfg_train)
    monkeypatch.setattr(FoldDataset, "target", lambda self, row: int(row["grade"] == "high"))
    monkeypatch.setattr(engine, "model_output", lambda model, x: model(x)[:, :2])
    scores, objects = train(cfg_train)
    assert isinstance(objects["criterion"], torch.nn.MultiMarginLoss)
    assert {"train/acc", "val/acc", "oof/acc"} <= scores.keys()
    with (tmp_path / "oof.csv").open() as stream:
        held = list(csv.DictReader(stream))
    assert [row["target"] for row in held] == ["0", "1", "0", "1"]
    assert "pred_1" in held[0] and "pred_2" not in held[0]
    report = json.loads((tmp_path / "fold_0/checkpoints/best.json").read_text())
    assert report["monitor"] == "val/acc"
    assert report["score"] == pytest.approx(float(scores["oof/acc"]))

    assert report["loss"] == report["metrics"]["val/loss"]
    assert "val/acc" in report["metrics"]
    printed = capsys.readouterr().out
    assert "acc=" in printed and "loss=" in printed
    with (tmp_path / "fold_0/csv/metrics.csv").open() as stream:
        fields = csv.DictReader(stream).fieldnames
    assert {"train/loss", "val/acc", "oof/acc"} <= set(fields)


def test_reject_checkpoint_path_escape(tmp_path):
    write, _, _ = checkpoint_files(tmp_path, filename="../outside", monitor="loss")
    with pytest.raises(ValueError, match="single filename"):
        write(0, 1, 0.1, 1)


def test_redact_config():
    from source.utils.logging import redact

    cfg = {"logger": [{"api_key": "secret", "tokens_per_batch": 32}], "seed": 42}
    assert redact(cfg)["logger"][0]["api_key"] == "[redacted]"
    assert cfg["logger"][0]["api_key"] == "secret"


@pytest.mark.parametrize("extension", ["ckpt", ".pt"])
def test_top_k_repeated_filename_does_not_replace_ranked_weight(tmp_path, extension):
    write, run, saver = checkpoint_files(
        tmp_path, filename="model", monitor="loss", save_top_k=3, extension=extension
    )
    for step, loss in [(1, 0.1), (2, 0.2), (2, 0.3)]:
        write(0, step, loss, loss)
    values = [_load_checkpoint(p)["state_dict"]["weight"].item() for p in run["ranked"]]
    assert sorted(values) == pytest.approx([0.1, 0.2, 0.3])
    assert all(p.endswith("." + saver.format) for p in run["ranked"])


def test_checkpoint_rejects_bad_extension(cfg_train, tmp_path):
    options = cfg_train.callbacks.model_checkpoint
    options.extension = "../outside"
    with pytest.raises(ValueError, match="format"):
        build_checkpoint(options)


@pytest.mark.parametrize("clip", [-1, 0, float("nan"), float("inf")])
def test_gradient_clip_rejects_invalid_values(clip):
    from source.engine import train_one_epoch

    model = torch.nn.Linear(1, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="gradient_clip_val"):
        train_one_epoch(
            model, [], torch.nn.CrossEntropyLoss(), optimizer, "cpu", max_grad_norm=clip
        )


def test_seed_shared_across_threads_but_not_independent_generator():
    import random
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from accelerate.utils import set_seed

    def draw():
        return random.random(), np.random.random(), torch.rand(()).item()

    generator = torch.Generator().manual_seed(7)
    with ThreadPoolExecutor(max_workers=1) as executor:
        set_seed(42)
        first = executor.submit(draw).result()
        second = draw()
        set_seed(42)
        assert draw() == first
        assert executor.submit(draw).result() == second
    expected = torch.rand(4, generator=torch.Generator().manual_seed(7))
    assert torch.equal(torch.rand(4, generator=generator), expected)
