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
from source.Inference import inference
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
    cfg.test = False
    cfg.trainer.limit_train_batches = 1.0
    cfg.trainer.limit_val_batches = 1.0


@pytest.mark.parametrize("folds", [[3], [3, 0], [4, 3, 2, 1, 0]])
def test_fold_selection_and_oof(cfg_train, tiny_mnist, tmp_path, folds):
    configure(cfg_train, tiny_mnist, folds)
    metrics, objects = train(cfg_train)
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
