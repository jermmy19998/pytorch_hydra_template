"""End-to-end folds and unlabeled inference with tiny local fixtures."""

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from PIL import Image

from source.dataset.io import resolve_folds
from source.inference import inference
from source.train import train
from source.utils import runtime


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def prediction(row):
    return max(range(10), key=lambda i: float(row[f"pred_{i}"]))


def configure(config, tiny_mnist, folds):
    HydraConfig().set_config(config)
    config.training.fold = folds
    config.data.data_dir = str(tiny_mnist)
    config.training.batch_size = 8
    config.trainer.limit_train_batches = 1.0
    config.trainer.limit_val_batches = 1.0


@pytest.mark.parametrize("folds", [[3], [3, 0], [4, 3, 2, 1, 0]])
def test_fold_selection_and_oof(cfg_train, tiny_mnist, tmp_path, folds):
    configure(cfg_train, tiny_mnist, folds)
    with patch.object(runtime, "build_device", wraps=runtime.build_device) as build_device:
        metrics, objects = train(cfg_train)
    build_device.assert_called_once()
    assert not any(key.startswith("test/") for key in metrics)
    assert list(cfg_train.training.fold) == folds
    assert {p.name for p in tmp_path.glob("fold_*") if p.is_dir()} == {
        f"fold_{fold}" for fold in folds
    }
    if len(folds) == 1:
        assert objects["cfg"].training.fold == folds[0]
    else:
        assert list(objects["folds"]) == folds
    merged = rows(tmp_path / "oof.csv")
    summary = json.loads((tmp_path / "cv_summary.json").read_text())
    assert summary["complete"] == (len(folds) == 5)
    assert summary["samples"] == len(merged)
    assert [int(r["fold"]) for r in rows(tmp_path / "cv_results.csv")] == folds
    assert list(merged[0]) == ["id", "fold", "target", *(f"pred_{i}" for i in range(10))]
    ids = [int(r["id"]) for r in merged]
    assert len(ids) == len(set(ids))
    assert list(dict.fromkeys(int(r["fold"]) for r in merged)) == folds
    if len(folds) == 5:
        assert sorted(ids) == list(range(32))
    for r in merged:
        assert int(r["target"]) == int(r["id"]) % 10
        assert sum(float(r[f"pred_{k}"]) for k in range(10)) == pytest.approx(1.0)
    accuracy = sum(prediction(r) == int(r["target"]) for r in merged) / len(merged)
    assert metrics["oof/acc"].item() == pytest.approx(accuracy)
    for fold in folds:
        directory = tmp_path / f"fold_{fold}"
        assert (directory / "checkpoints/last.ckpt").is_file()
        assert rows(directory / "oof.csv") == [r for r in merged if int(r["fold"]) == fold]
    for result in objects.get("folds", {folds[0]: objects}).values():
        assert "oof" not in result


def test_indexed_inference_without_training_config(tiny_mnist):
    from source.inference import prediction_data

    cfg = OmegaConf.create(
        {"paths": {"data_dir": str(tiny_mnist)}, "batch_size": 4, "num_workers": 0}
    )
    loader, ids, rows = prediction_data(cfg, {})
    assert rows is None
    assert len(ids) == len(loader.dataset) == 32
    images, _ = next(iter(loader))
    assert images.shape == (4, 1, 28, 28)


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


@pytest.mark.parametrize("folds", [[], [0, 0], [-1], [5], [False], None])
def test_bad_folds(cfg_train, folds):
    cfg_train.training.fold = folds
    with pytest.raises(ValueError):
        resolve_folds(cfg_train)


def test_fold_shorthand(cfg_train):
    from source.utils.runtime import fold_overrides

    assert fold_overrides(["fold=03"]) == ['fold="03"']
    assert fold_overrides(["fold=2"]) == ["fold=2"]
    assert fold_overrides(["fold=[0,3]"]) == ["fold=[0,3]"]
    assert fold_overrides(["fold=0,3", "seed=42"]) == ["fold=[0,3]", "seed=42"]
    assert fold_overrides(["fold=all"]) == ["fold=all"]
    assert fold_overrides(["-m", "seed=1,2"]) == ["-m", "seed=1,2"]
    with pytest.raises(ValueError):
        fold_overrides(["fold=0,3", "data.folds=[0]"])
    with pytest.raises(ValueError):
        fold_overrides(["fold=0,,2"])
    cfg_train.training.fold = "all"
    assert resolve_folds(cfg_train) == [0, 1, 2, 3, 4]


def test_single_gpu_runs_all_folds_in_order(cfg_train, tiny_mnist, monkeypatch):
    configure(cfg_train, tiny_mnist, "all")
    cfg_train.trainer.accelerator = "auto"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, objects = train(cfg_train)
    assert list(objects["folds"]) == [0, 1, 2, 3, 4]


def test_auto_gpu_folds(cfg_train, tiny_mnist, tmp_path, monkeypatch, capfd):
    """Exercise spawned CPU workers with two simulated CUDA slots."""
    configure(cfg_train, tiny_mnist, [2, 0, 1])
    (tiny_mnist / "fold.csv").write_text(
        "sample_id,fold\n" + "".join(f"{i},{i % 3}\n" for i in range(32))
    )
    cfg_train.trainer.accelerator = "auto"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    spawn = torch.multiprocessing.spawn

    def cpu_spawn(fn, args, nprocs):
        assert nprocs == 2
        for job in args[1]:
            job["trainer"]["accelerator"] = "cpu"
        return spawn(fn, args, nprocs=nprocs)

    monkeypatch.setattr(torch.multiprocessing, "spawn", cpu_spawn)
    metrics, objects = train(cfg_train)
    logs = capfd.readouterr().err
    for fold, gpu in [(2, 3), (0, 1), (1, 3)]:
        assert f"Training fold {fold} on GPU {gpu}" in logs
    assert list(objects["folds"]) == [2, 0, 1]
    assert len(rows(tmp_path / "oof.csv")) == 32
    assert json.loads((tmp_path / "cv_summary.json").read_text())["complete"]
    assert "oof/acc" in metrics
    for fold in [2, 0, 1]:
        assert (tmp_path / f"fold_{fold}/checkpoints/last.ckpt").is_file()


def test_oof_calls_validation_on_full_fold(cfg_train, tiny_mnist, tmp_path, monkeypatch):
    from source import engine

    configure(cfg_train, tiny_mnist, [0])
    cfg_train.training.batch_size = 4
    cfg_train.trainer.limit_val_batches = 1
    cfg_train.metric.monitor = "val/loss"
    cfg_train.metric.mode = "min"
    calls = []
    original = engine.valid_one_epoch

    def validate(*args, **kwargs):
        result = original(*args, **kwargs)
        scores, _, logits, targets = result
        assert len(logits) == len(targets)
        calls.append(len(targets))
        if len(targets) == 7:
            scores["custom"] = 0.75
        return result

    monkeypatch.setattr(engine, "valid_one_epoch", validate)
    metrics, objects = train(cfg_train)
    assert calls == [4, 7]
    assert metrics["oof/custom"].item() == 0.75
    assert metrics["cv/mean"] == metrics["oof/loss"]
    assert metrics["val/loss_best"] == metrics["val/loss"]
    from source.engine.checkpoint import _load_checkpoint

    state = _load_checkpoint(objects["best_model_path"], resume=True)
    assert state["monitor"] == "val/loss" and state["mode"] == "min"
    assert state["best_score"] == pytest.approx(metrics["val/loss"].item())
    assert len(rows(tmp_path / "oof.csv")) == 7
    assert rows(tmp_path / "cv_results.csv")[0]["oof/custom"] == "0.75"


def test_fold_without_oof(cfg_train, tiny_mnist, tmp_path):
    configure(cfg_train, tiny_mnist, [0])
    cfg_train.oof = False
    cfg_train.snapshot = False
    metrics, _ = train(cfg_train)
    assert not list(tmp_path.rglob("snapshot*"))
    from source.inference import resolve_checkpoints

    folder = tmp_path / "fold_0"
    assert resolve_checkpoints(OmegaConf.create({"cv_dir": str(folder)}))[0] == [
        folder / "checkpoints/best.ckpt"
    ]
    assert "test/acc" not in metrics and "val/acc" in metrics
    assert not list(tmp_path.rglob("oof.csv"))
    assert not (tmp_path / "cv_summary.json").exists()


def test_last_only_fold_index(cfg_train, tiny_mnist, tmp_path):
    """Last-only runs remain usable for inference without claiming a best checkpoint."""
    from source.inference import resolve_checkpoints

    configure(cfg_train, tiny_mnist, [3, 0])
    cfg_train.callbacks.model_checkpoint.save_top_k = 0
    cfg_train.snapshot = False
    _, objects = train(cfg_train)
    assert all(not result["best_model_path"] for result in objects["folds"].values())
    assert resolve_checkpoints(OmegaConf.create({"cv_dir": str(tmp_path)}))[0] == [
        tmp_path / f"fold_{fold}/checkpoints/last.ckpt" for fold in (3, 0)
    ]


def test_oof_requires_folds(cfg_train):
    cfg_train.data.fold_csv = None
    with pytest.raises(FileNotFoundError, match="gen_fold"):
        train(cfg_train)


def test_csv_volume_pipeline(cfg_train, tmp_path):
    from hydra import compose, initialize

    from source.analyze import load_oof
    from source.dataset.io import read_rows
    from source.inference import resolve_checkpoints

    manifest = tmp_path / "custom.csv"
    run = tmp_path / "run"
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "image", "cv", "volume_id", "slice_id", "volume_target"])
        for v in range(5):
            for z in (1, 0):
                name = f"v{v}_{z}.png"
                Image.new("L", (12, 12), color=v * 35 + z).save(tmp_path / name)
                writer.writerow([f"{v:02}_{z}", name, "A" if v < 2 else 7, f"V{v}", z, v % 2])
    original = manifest.read_bytes()
    configure(cfg_train, tmp_path, "all")
    cfg_train.paths.output_dir = str(run)
    cfg_train.data.fold_csv = str(manifest)
    cfg_train.data.columns.sample_id = "uid"
    cfg_train.data.columns.filepath = "image"
    cfg_train.data.columns.fold = "cv"
    cfg_train.model.num_classes = 2
    cfg_train.aggregation = "topk_mean"
    cfg_train.top_k = 1
    scores, _ = train(cfg_train)
    assert manifest.read_bytes() == original
    assert "oof/acc" in scores and "val/acc" in scores
    assert len(rows(run / "oof_volume.csv")) == 5
    assert len(rows(run / "oof.csv")) == 10
    assert all("target" not in r for r in rows(run / "oof.csv"))
    assert len(rows(run / "fold_A/oof.csv")) == 4
    assert len(rows(run / "fold_7/oof.csv")) == 6
    summary = json.loads((run / "cv_summary.json").read_text())
    assert summary["complete"] and summary["volumes"] == 5
    assert float(scores["oof/acc"]) == pytest.approx(summary["oof_accuracy"])
    saved = read_rows(run / "fold.csv")
    assert saved["00_0"]["fold"] == "A"
    assert (run / "fold_A/repro/snapshot/fold.csv").read_bytes() == (run / "fold.csv").read_bytes()
    with initialize(config_path="../configs"):
        cfg = compose(
            config_name="analyze",
            overrides=[
                "level=volume",
                "launch=false",
                f"cv_dir={run}",
                f"paths.output_dir={tmp_path}/result",
            ],
        )
        _, volumes = load_oof(cfg)
        assert len(volumes) == 5
        assert all(row["slice_id"] == "1" for row in volumes)
        assert sum(v["target"] == v["prediction"] for v in volumes) / 5 == pytest.approx(
            summary["oof_accuracy"]
        )
        cfg.level = "sample"
        with pytest.raises(ValueError, match="slice labels"):
            load_oof(cfg)
        opts = [
            f"cv_dir={run}",
            f"input_csv={run}/fold.csv",
            "model.num_classes=2",
            f"output_file={tmp_path}/pred.csv",
            "folds=[A]",
        ]
        job = compose(config_name="inference", overrides=opts)
        assert len(resolve_checkpoints(job)[0]) == 1
        assert inference(job).shape == (10, 2)
        assert len(rows(tmp_path / "pred_volume.csv")) == 5
        (run / "fold.csv").write_text((run / "fold.csv").read_text().replace("V1", "V9"))
        with pytest.raises(ValueError, match="changed"):
            resolve_checkpoints(job)
        with pytest.raises(ValueError, match="changed"):
            load_oof(cfg)


def test_fold_csv_generation_and_protection(tmp_path):
    from source.dataset.io import check_groups, read_rows, write_rows
    from source.gen_fold import generate

    samples = {i: {"sample_id": i, "target": i % 2, "group_id": str(i // 2)} for i in range(24)}
    generate(samples, 3, 42, "auto")
    path = tmp_path / "fold.csv"
    write_rows(samples, path)
    saved = read_rows(path)
    assert {r["fold"] for r in saved.values()} == {1, 2, 3}
    with pytest.raises(FileExistsError):
        write_rows(samples, path)
    with pytest.raises(ValueError, match="already"):
        generate(saved, 2, 0, "auto")
    saved[0]["fold"] = "different"
    with pytest.raises(ValueError, match="leakage"):
        check_groups(saved)
    path.write_text("sample_id,fold\nfoo,1\nfoo,2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_rows(path)


@pytest.mark.parametrize(
    ("method", "expected"),
    [("mean", 0.4), ("max", 0.8), ("topk_mean", 0.55), ("vote", 1 / 3), ("weighted_mean", 0.8)],
)
def test_volume_pooling(method, expected):
    from source.engine.aggregation import pool

    probs = pool([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]], method, 2, [0, 1, 0])
    assert probs[1] == pytest.approx(expected)
    assert probs.sum() == pytest.approx(1)


def test_grouped_image_review_checks_fold_boundaries(tmp_path):
    from source.analyze import volume_rows

    (tmp_path / "oof_volume.csv").write_text("id,fold,target,pred_0,pred_1\nv,1,0,1,0\n")
    records = {i: {"volume_id": "v", "fold": 1, "slice_id": i} for i in (2, 0, 1)}
    images, _ = volume_rows(tmp_path, records)
    assert images["v"]["slice_id"] == 1
    with pytest.raises(ValueError, match="Duplicate slice_id"):
        volume_rows(tmp_path, {**records, 3: records[0]})
    records[0]["fold"] = 2
    with pytest.raises(ValueError, match="crosses folds"):
        volume_rows(tmp_path, records)


def test_inference_protects_input(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("sample_id\n1\n")
    weights = tmp_path / "best.pt"
    weights.touch()
    cfg = OmegaConf.create(
        {"ckpt_path": str(weights), "input_csv": str(source), "output_file": str(source)}
    )
    with pytest.raises(FileExistsError, match="overwrite"):
        inference(cfg)
    assert source.read_text() == "sample_id\n1\n"


class NamedSamples(torch.utils.data.Dataset):
    def __init__(self, rows, transform):
        self.labels = [int(r["target"]) for r in rows.values()]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return torch.randn(1, 28, 28, generator=torch.Generator().manual_seed(i)), self.labels[i]


def test_custom_dataset_no_paths_or_records(cfg_train, tmp_path):
    from hydra.utils import execution_whitelist

    HydraConfig().set_config(cfg_train)
    path = tmp_path / "input.csv"
    path.write_text("sample_id,fold,target\nz,0,1\nb,1,1\na,0,0\nc,1,0\n")
    cfg_train.data.fold_csv = str(path)
    cfg_train.data.dataset._target_ = f"{__name__}.NamedSamples"
    cfg_train.data.indexed_dataset._target_ = "missing.Unused"
    with execution_whitelist(f"{__name__}.NamedSamples"):
        _, objects = train(cfg_train)
    assert not hasattr(objects["split"].valid, "records")
    held = rows(tmp_path / "fold_0/oof.csv")
    assert [(r["id"], r["target"]) for r in held] == [("z", "1"), ("a", "0")]


def test_rgb_rectangular_directory_and_unlabeled_csv(cfg_train, tmp_path):
    from hydra import compose, initialize

    HydraConfig().set_config(cfg_train)
    images = tmp_path / "rgb"
    images.mkdir()
    for i in range(4):
        Image.new("RGB", (37, 26), (50 * i, 20, 10)).save(images / f"{i}.png")
    path = tmp_path / "input.csv"
    path.write_text(
        "file,fold,label\n" + "".join(f"rgb/{i}.png,{i // 2},{i % 2}\n" for i in range(4))
    )
    cfg_train.model.in_chans = 3
    cfg_train.data.input_type = "rgb"
    cfg_train.data.image_size = [32, 48]
    cfg_train.data.columns.filepath = "file"
    cfg_train.data.columns.target = "label"
    cfg_train.data.fold_csv = str(path)
    cfg_train.hash_files = True
    _, objects = train(cfg_train)
    assert objects["split"].valid[0][0].shape == (3, 32, 48)
    with initialize(config_path="../configs"):
        job = compose(
            config_name="inference",
            overrides=[
                f"cv_dir={tmp_path}",
                "model.in_chans=3",
                f"input_dir={images}",
                f"output_file={tmp_path}/out.csv",
                "data.columns.filepath=file",
                "data.columns.target=label",
                "trainer.accelerator=cpu",
            ],
        )
    directory = inference(job)
    job.input_dir = None
    unlabeled = tmp_path / "predict.csv"
    unlabeled.write_text("file\n" + "".join(f"rgb/{i}.png\n" for i in range(4)))
    job.input_csv = str(unlabeled)
    torch.testing.assert_close(inference(job), directory)
    cfg_train.ckpt_path = str(tmp_path / "fold_0/checkpoints/last.ckpt")
    cfg_train.paths.output_dir = str(tmp_path / "continued")
    cfg_train.training.epochs = 2
    Image.new("RGB", (37, 26), "red").save(images / "0.png")
    with pytest.raises(ValueError, match="data_sha256"):
        train(cfg_train)


def test_overfit_does_not_change_oof_data(cfg_train, tmp_path):
    HydraConfig().set_config(cfg_train)
    cfg_train.trainer.overfit_batches = 1
    cfg_train.training.batch_size = 4
    cfg_train.snapshot = False
    _, result = train(cfg_train)
    held = rows(tmp_path / "fold_0/oof.csv")
    assert [int(r["id"]) for r in held] == result["split"].valid.indices
    assert len(held) > cfg_train.data.batch_size


def test_oof_keeps_last_training_weights(cfg_train, tmp_path, monkeypatch):
    from source import engine

    HydraConfig().set_config(cfg_train)
    cfg_train.training.epochs = 2
    cfg_train.snapshot = False
    original = engine.valid_one_epoch
    values = iter([1.0, 0.0])

    def validate(*args, **kwargs):
        result = original(*args, **kwargs)
        scores = result[0]
        scores["acc"] = next(values, scores["acc"])
        return result

    monkeypatch.setattr(engine, "valid_one_epoch", validate)
    _, result = train(cfg_train)
    last = torch.load(tmp_path / "fold_0/checkpoints/last.ckpt", weights_only=True)
    best = torch.load(result["best_model_path"], weights_only=True)
    assert best["epoch"] == 0 and last["epoch"] == 1
    torch.testing.assert_close(result["model"].state_dict(), last["model"])


@pytest.mark.parametrize("folds", [[3], [3, 0]])
def test_oof_reads_selected_best_only_after_training(
    cfg_train, tiny_mnist, tmp_path, folds, capsys
):
    from grayai.inference import OOF

    from source.engine import checkpoint

    configure(cfg_train, tiny_mnist, folds)
    cfg_train.snapshot = False
    cfg_train.callbacks.model_checkpoint.extension = "pt"
    paths = []
    load = checkpoint.load_weights

    def read_best(model, path):
        assert all((tmp_path / f"fold_{f}/run.json").is_file() for f in folds)
        paths.append(Path(path))
        return load(model, path)

    with (
        patch.object(checkpoint, "load_weights", side_effect=read_best),
        patch("grayai.inference.OOF", wraps=OOF) as collector,
    ):
        train(cfg_train)
    assert paths == [tmp_path / f"fold_{f}/checkpoints/best.pt" for f in folds]
    assert sum(call.kwargs.get("summary", False) for call in collector.call_args_list) == 1
    assert "Validation" in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["target", "missing", "duplicate"])
def test_oof_rejects_invalid_samples(cfg_train, tmp_path, monkeypatch, problem):
    from source import engine

    HydraConfig().set_config(cfg_train)
    cfg_train.snapshot = False
    valid = engine.valid_one_epoch

    def wrong_labels(*args, **kwargs):
        scores, loss, logits, targets = valid(*args, **kwargs)
        if problem == "target":
            targets = targets + 1
        elif problem == "missing":
            targets = targets[:-1]
        return scores, loss, logits, targets

    manifest = Path(cfg_train.data.data_dir) / "fold.csv"
    if problem == "duplicate":
        manifest.write_text(manifest.read_text() + "0,0\n")
    else:
        manifest.write_text("sample_id,fold,target\n0,0,0\n1,1,1\n2,0,2\n3,1,3\n")
    monkeypatch.setattr(engine, "valid_one_epoch", wrong_labels)
    expected = {"target": "Mismatched target", "missing": "shorter", "duplicate": "Duplicate"}
    with pytest.raises(ValueError, match=expected[problem]):
        train(cfg_train)
    assert not (tmp_path / "oof.csv").exists()


def test_oof_requires_best(cfg_train, tmp_path):
    HydraConfig().set_config(cfg_train)
    cfg_train.trainer.check_val_every_n_epoch = 2
    with pytest.raises(ValueError, match="No best checkpoint"):
        train(cfg_train)
    assert not (tmp_path / "oof.csv").exists()


def test_oof_disabled_checkpoint_skips_export(cfg_train, tmp_path, caplog):
    HydraConfig().set_config(cfg_train)
    cfg_train.callbacks = None
    scores, _ = train(cfg_train)
    assert "val/acc" in scores and "oof/acc" not in scores
    assert "Skipping OOF" in caplog.text
    assert not list(tmp_path.rglob("oof.csv"))


def test_configured_accuracy_in_training_and_oof(cfg_train, tmp_path):
    from torchmetrics.functional.classification import multiclass_accuracy

    HydraConfig().set_config(cfg_train)
    cfg_train.training.fold = [0, 1]
    cfg_train.metric.acc = {
        "_target_": "torchmetrics.classification.MulticlassAccuracy",
        "average": "macro",
        "num_classes": "${training.num_classes}",
    }
    cfg_train.logger = OmegaConf.create(
        {"csv": {"_target_": "grayai.callbacks.CSVLogger", "save_dir": "${paths.output_dir}"}}
    )
    scores, result = train(cfg_train)
    assert {"train/acc", "val/acc", "oof/acc"} <= scores.keys()
    records = rows(tmp_path / "oof.csv")
    expected = multiclass_accuracy(
        torch.tensor([prediction(r) for r in records]),
        torch.tensor([int(r["target"]) for r in records]),
        num_classes=10,
        average="macro",
    )
    assert scores["oof/acc"].item() == pytest.approx(expected.item())
    summary = json.loads((tmp_path / "cv_summary.json").read_text())
    assert summary["oof_metrics"] == {"acc": summary["oof_accuracy"]}
    for fold in result["folds"]:
        folder = tmp_path / f"fold_{fold}"
        run = json.loads((folder / "run.json").read_text())
        assert run["metric_targets"] == {"acc": cfg_train.metric.acc._target_}
        assert run["monitor"] == "val/acc"
        assert "val/acc" in rows(folder / "csv/metrics.csv")[0]


def test_grayai_named_folds_roundtrip(cfg_train, tmp_path):
    from types import SimpleNamespace

    from source.analyze import load_oof

    HydraConfig().set_config(cfg_train)
    cfg_train.training.fold = ["valid", 7]
    cfg_train.training.batch_size = 4
    cfg_train.snapshot = False
    manifest = Path(cfg_train.data.data_dir) / "fold.csv"
    manifest.write_text("sample_id,fold\n0,7\n1,valid\n2,7\n3,valid\n")
    train(cfg_train)
    merged = rows(tmp_path / "oof.csv")
    assert [(r["id"], r["fold"]) for r in merged] == [
        ("1", "8"),
        ("3", "8"),
        ("0", "7"),
        ("2", "7"),
    ]
    _, held = load_oof(SimpleNamespace(cv_dir=tmp_path, level="sample", fold="valid"))
    assert [r["sample_id"] for r in held] == [1, 3]
    assert all(r["fold"] == "valid" for r in held)


def test_oof_sample_weighted_loss(cfg_train):
    from source.utils.logging import report_cv

    table = [
        {"fold": 0, "samples": 3, "oof/loss": 1.0, "oof/acc": 1.0},
        {"fold": 1, "samples": 1, "oof/loss": 3.0, "oof/acc": 0.0},
    ]
    scores = report_cv(cfg_train, table, {"acc": 0.75}, 4, 0)
    assert scores["cv/mean"] == 0.5
    assert scores["oof/acc"] == 0.75
    assert scores["oof/loss"] == 1.5


def test_volume_metric_receives_probabilities_and_whole_volumes():
    from source.engine.aggregation import complete_batches, evaluate_volumes

    records = [
        {"volume_id": v, "volume_target": y} for v, y in zip("ABAB", [0, 1, 0, 1], strict=True)
    ]
    assert complete_batches(records, 1, 2) == 2
    probs = torch.tensor([[0.7, 0.3], [0.6, 0.4], [0.7, 0.3], [0.6, 0.4]])
    scores, _, _ = evaluate_volumes(records, probs, {"acc": 1.0}, "mean", 1, None)
    assert scores == {"acc": 0.5}


def test_inference_cannot_overwrite_input_image(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    img = folder / "sample.png"
    Image.new("L", (28, 28)).save(img)
    original = img.read_bytes()
    checkpoint = tmp_path / "weights.ckpt"
    checkpoint.touch()
    cfg = OmegaConf.create(
        {
            "input_dir": str(folder),
            "output_file": str(img),
            "ckpt_path": str(checkpoint),
            "batch_size": 1,
            "num_workers": 0,
        }
    )
    with pytest.raises(FileExistsError, match="input image"):
        inference(cfg)
    assert img.read_bytes() == original


def test_multiclass_topk_and_volume_csv(tmp_path):
    from source.dataset.io import write_volumes
    from source.engine.aggregation import aggregate, pool

    probabilities = torch.tensor([[0.7, 0.1, 0.2], [0.1, 0.3, 0.6]], dtype=torch.float64)
    pooled = pool(probabilities, "topk_mean", 5, None)
    torch.testing.assert_close(pooled, probabilities.mean(dim=0))
    records = [{"volume_id": "v", "target": 0}] * 2
    volumes = aggregate(records, probabilities, "max", 1)
    expected = torch.tensor([0.7, 0.3, 0.6], dtype=torch.float64) / 1.6
    torch.testing.assert_close(volumes["v"]["probs"], expected)
    path = tmp_path / "volume.csv"
    write_volumes(path, volumes)
    row = rows(path)[0]
    assert [float(row[f"prob_{i}"]) for i in range(3)] == pytest.approx(expected.tolist())


def test_metric_uses_independent_state_for_each_pass():
    from source.engine.metrics import metric

    train, valid = metric(), metric()
    train.update(torch.tensor([0, 1]), torch.tensor([0, 0]))
    valid.update(torch.tensor([1]), torch.tensor([1]))
    assert train.compute().item() == 0.5
    assert valid.compute().item() == 1.0
