"""End-to-end folds and unlabeled inference with tiny local fixtures."""

import csv
import json
from pathlib import Path

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from PIL import Image

from source.dataset.components.folds import selected_folds
from source.inference import inference
from source.train import train
from source.utils.oof import merge_oof


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def configure(cfg, tiny_mnist, folds):
    HydraConfig().set_config(cfg)
    cfg.data.folds = folds
    cfg.data.data_dir = str(tiny_mnist)
    cfg.data.batch_size = 8
    cfg.trainer.limit_train_batches = 1.0
    cfg.trainer.limit_val_batches = 1.0


@pytest.mark.parametrize("folds", [[3], [3, 0], [4, 3, 2, 1, 0]])
def test_fold_selection_and_oof(cfg_train, tiny_mnist, tmp_path, folds):
    configure(cfg_train, tiny_mnist, folds)
    metrics, objects = train(cfg_train)
    assert not any(key.startswith("test/") for key in metrics)
    assert cfg_train.data.fold is None
    if len(folds) == 1:
        assert objects["cfg"].data.fold == folds[0]
    else:
        assert list(objects["folds"]) == folds
    merged = rows(tmp_path / "oof.csv")
    summary = json.loads((tmp_path / "cv_summary.json").read_text())
    assert summary["complete"] == (len(folds) == 5)
    assert summary["samples"] == len(merged)
    assert [int(r["fold"]) for r in rows(tmp_path / "cv_results.csv")] == folds
    ids = [int(r["sample_id"]) for r in merged]
    assert ids == sorted(set(ids))
    if len(folds) == 5:
        assert ids == list(range(32))
    for r in merged:
        assert int(r["target"]) == int(r["sample_id"]) % 10
        assert sum(float(r[f"prob_{k}"]) for k in range(10)) == pytest.approx(1.0)
    accuracy = sum(r["prediction"] == r["target"] for r in merged) / len(merged)
    assert metrics["oof/acc"].item() == pytest.approx(accuracy)
    for fold in folds:
        directory = tmp_path / f"fold_{fold}"
        assert (directory / "checkpoints/last.ckpt").is_file()
        assert rows(directory / "oof.csv") == [r for r in merged if int(r["fold"]) == fold]
    broken = tmp_path / f"fold_{folds[0]}" / "oof.csv"
    with broken.open("a") as file:
        file.write(broken.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        merge_oof({folds[0]: broken}, tmp_path, pool_size=32, num_folds=5)


def test_single_and_ensemble_images(cfg_train, tiny_mnist, tmp_path):
    configure(cfg_train, tiny_mnist, [0, 1])
    _, results = train(cfg_train)
    paths = [entry["best_model_path"] for entry in results["folds"].values()]
    images = tmp_path / "images"
    (images / "sub").mkdir(parents=True)
    Image.new("RGB", (13, 42), "white").save(images / "sub/a.png")
    Image.new("L", (28, 28), 0).save(images / "a.png")
    cfg = OmegaConf.create(
        {
            "model": cfg_train.model,
            "trainer": cfg_train.trainer,
            "input_dir": str(images),
            "batch_size": 1,
            "num_workers": 0,
            "output_file": str(tmp_path / "predictions.csv"),
            "ckpt_paths": None,
            "ckpt_path": None,
        }
    )
    singles = []
    for path in paths:
        cfg.ckpt_path = path
        singles.append(inference(cfg))
    cfg.ckpt_path = None
    cfg.ckpt_paths = paths
    averaged = inference(cfg)
    torch.testing.assert_close(averaged, torch.stack(singles).mean(0))
    cfg.ckpt_paths = None
    cfg.cv_dir = str(tmp_path)
    torch.testing.assert_close(inference(cfg), averaged)
    cfg.folds = [1]
    torch.testing.assert_close(inference(cfg), singles[1])
    cfg.folds = [0, 1]
    torch.testing.assert_close(inference(cfg), averaged)
    assert averaged.shape == (2, 10)
    predictions = rows(Path(cfg.output_file))
    assert [r["sample_id"] for r in predictions] == ["a.png", "sub/a.png"]
    assert [int(r["prediction"]) for r in predictions] == averaged.argmax(1).tolist()
    cfg.ckpt_path = paths[0]
    with pytest.raises(ValueError, match="exactly one"):
        inference(cfg)


@pytest.mark.parametrize("folds", [[], [0, 0], [-1], [5], [False], 1])
def test_bad_folds(cfg_train, folds):
    cfg_train.data.folds = folds
    with pytest.raises(ValueError):
        selected_folds(cfg_train)


def test_fold_shorthand(cfg_train):
    from source.dataset.components.folds import fold_overrides

    assert fold_overrides(["fold=2"]) == ["data.folds=[2]"]
    assert fold_overrides(["fold=0,3", "seed=42"]) == ["data.folds=[0,3]", "seed=42"]
    assert fold_overrides(["fold=all"]) == ["data.folds=all"]
    assert fold_overrides(["-m", "seed=1,2"]) == ["-m", "seed=1,2"]
    with pytest.raises(ValueError):
        fold_overrides(["fold=0,3", "data.folds=[0]"])
    with pytest.raises(ValueError):
        fold_overrides(["fold=0,,2"])
    cfg_train.data.folds = "all"
    cfg_train.data.num_folds = 3
    assert selected_folds(cfg_train) == [0, 1, 2]


def test_gpu_selection(cfg_train, monkeypatch):
    from source.utils.parallel import fold_devices

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert fold_devices(cfg_train, [3, 0, 1]) == ["3", "1"]
    assert fold_devices(cfg_train, [2]) == ["3"]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(ValueError, match="CUDA"):
        fold_devices(cfg_train, [0, 1])
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(ValueError, match="DDP"):
        fold_devices(cfg_train, [0, 1])


def test_parallel_fold_pool(cfg_train, tiny_mnist, tmp_path, monkeypatch):
    """Exercise the real spawn pool on CPU, including a third queued fold."""
    from source.utils import parallel

    configure(cfg_train, tiny_mnist, [2, 0, 1])
    cfg_train.data.num_folds = 3
    cfg_train.parallel = True
    monkeypatch.setattr(parallel, "fold_devices", lambda *_: ["0", "1"])
    spawn = parallel.parallel_folds

    def cpu_pool(jobs, devices):
        for job in jobs:
            assert job.trainer.accelerator == "gpu"
            job.trainer.accelerator = "cpu"
        return spawn(jobs, devices)

    monkeypatch.setattr(parallel, "parallel_folds", cpu_pool)
    metrics, objects = train(cfg_train)
    assert list(objects["folds"]) == [2, 0, 1]
    assert len(rows(tmp_path / "oof.csv")) == 32
    assert json.loads((tmp_path / "cv_summary.json").read_text())["complete"]
    assert "oof/acc" in metrics
    for fold in [2, 0, 1]:
        assert (tmp_path / f"fold_{fold}/checkpoints/last.ckpt").is_file()


def test_oof_calls_validation_on_full_fold(cfg_train, tiny_mnist, tmp_path, monkeypatch):
    from source import engine

    configure(cfg_train, tiny_mnist, [0])
    cfg_train.data.batch_size = 4
    cfg_train.trainer.limit_val_batches = 1
    cfg_train.metric.monitor = "val/loss"
    cfg_train.metric.mode = "min"
    calls = []
    original = engine.valid_one_epoch

    def validate(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(kwargs.get("return_predictions", False))
        if calls[-1]:
            assert kwargs["sync_dist"] is False
            scores, predictions, targets = result
            assert len(targets) == len(predictions) == 7
            scores["custom"] = 0.75
        return result

    monkeypatch.setattr(engine, "valid_one_epoch", validate)
    metrics, objects = train(cfg_train)
    assert calls == [False, True]
    assert metrics["oof/custom"].item() == 0.75
    assert metrics["cv/mean"] == metrics["oof/loss"]
    assert metrics["val/loss_best"] == metrics["val/loss"]
    state = torch.load(objects["best_model_path"], map_location="cpu", weights_only=True)
    assert state["monitor"] == "val/loss" and state["mode"] == "min"
    assert state["best_score"] == pytest.approx(metrics["val/loss"].item())
    assert len(rows(tmp_path / "oof.csv")) == 7
    assert rows(tmp_path / "cv_results.csv")[0]["oof/custom"] == "0.75"


def test_fold_without_oof(cfg_train, tiny_mnist, tmp_path):
    configure(cfg_train, tiny_mnist, [0])
    cfg_train.oof = False
    metrics, _ = train(cfg_train)
    assert "test/acc" not in metrics and "val/acc" in metrics
    assert not list(tmp_path.rglob("oof.csv"))
    assert not (tmp_path / "cv_summary.json").exists()


def test_oof_requires_folds(cfg_train):
    cfg_train.oof = True
    with pytest.raises(ValueError, match="requires fold training"):
        train(cfg_train)


def test_scalar_regression_oof_and_inference(tiny_mnist, tmp_path):
    from hydra import compose, initialize

    with initialize(version_base="1.3", config_path="../configs"):
        opts = ["task=regression", f"paths.data_dir={tiny_mnist}", f"paths.output_dir={tmp_path}"]
        cfg = compose(
            config_name="train",
            return_hydra_config=True,
            overrides=[
                *opts,
                "data.folds=all",
                "data.num_folds=2",
                "data.batch_size=8",
                "trainer.max_epochs=1",
            ],
        )
        HydraConfig().set_config(cfg)
        metrics, _ = train(cfg)
        predictions = rows(tmp_path / "oof.csv")
        assert len(predictions) == 32
        assert set(predictions[0]) == {"sample_id", "fold", "target", "prediction"}
        errors = torch.tensor([float(r["prediction"]) - float(r["target"]) for r in predictions])
        torch.testing.assert_close(metrics["oof/rmse"], errors.square().mean().sqrt())
        torch.testing.assert_close(metrics["oof/mae"], errors.abs().mean())
        config = compose(config_name="inference", overrides=[*opts, f"cv_dir={tmp_path}"])
        assert inference(config).shape == (32,)
        assert set(rows(tmp_path / "predictions.csv")[0]) == {"sample_id", "prediction"}
