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
from source.oof import merge_oof
from source.train import train


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def configure(cfg, tiny_mnist, folds):
    HydraConfig().set_config(cfg)
    cfg.fold = folds
    cfg.data.data_dir = str(tiny_mnist)
    cfg.data.batch_size = 8
    cfg.trainer.limit_train_batches = 1.0
    cfg.trainer.limit_val_batches = 1.0


@pytest.mark.parametrize("folds", [[3], [3, 0], [4, 3, 2, 1, 0]])
def test_fold_selection_and_oof(cfg_train, tiny_mnist, tmp_path, folds):
    configure(cfg_train, tiny_mnist, folds)
    metrics, objects = train(cfg_train)
    assert not any(key.startswith("test/") for key in metrics)
    assert list(cfg_train.fold) == folds
    if len(folds) == 1:
        assert objects["cfg"].fold == folds[0]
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
        merge_oof({folds[0]: broken}, tmp_path)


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
    cfg_train.fold = folds
    with pytest.raises(ValueError):
        selected_folds(cfg_train)


def test_fold_shorthand(cfg_train):
    from source.dataset.components.folds import fold_overrides

    assert fold_overrides(["fold=2"]) == ["fold=[2]"]
    assert fold_overrides(["fold=0,3", "seed=42"]) == ["fold=[0,3]", "seed=42"]
    assert fold_overrides(["fold=all"]) == ["fold=all"]
    assert fold_overrides(["-m", "seed=1,2"]) == ["-m", "seed=1,2"]
    with pytest.raises(ValueError):
        fold_overrides(["fold=0,3", "data.folds=[0]"])
    with pytest.raises(ValueError):
        fold_overrides(["fold=0,,2"])
    cfg_train.fold = "all"
    assert selected_folds(cfg_train) == [0, 1, 2, 3, 4]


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
    (tiny_mnist / "fold.csv").write_text(
        "sample_id,fold\n" + "".join(f"{i},{i % 3}\n" for i in range(32))
    )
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
    cfg_train.data.fold_csv = None
    with pytest.raises(FileNotFoundError, match="gen_fold"):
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
                "fold=all",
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


def test_csv_volume_pipeline(cfg_train, tmp_path):
    from zipfile import ZipFile

    from hydra import compose, initialize

    from source.analyze import analyze
    from source.dataset.components.manifest import read_rows
    from source.inference import checkpoint_paths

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
    cfg_train.data.input_type = "2.5d"
    cfg_train.model.net.input_size = 2352
    cfg_train.model.net.output_size = 2
    cfg_train.metric.monitor = "val/volume_acc"
    cfg_train.aggregation = "topk_mean"
    cfg_train.top_k = 1
    scores, _ = train(cfg_train)
    assert manifest.read_bytes() == original
    assert "oof/acc" not in scores and "val/acc" not in scores
    assert len(rows(run / "oof_volume.csv")) == 5
    assert len(rows(run / "oof.csv")) == 10
    assert {r["target"] for r in rows(run / "oof.csv")} == {""}
    assert len(rows(run / "fold_A/oof.csv")) == 4
    assert len(rows(run / "fold_7/oof.csv")) == 6
    summary = json.loads((run / "cv_summary.json").read_text())
    assert summary["complete"] and summary["volumes"] == 5
    saved = read_rows(run / "fold.csv")
    assert saved["00_0"]["fold"] == "A"
    with ZipFile(next((run / "fold_A/repro").glob("*.zip"))) as archive:
        assert archive.read("fold.csv") == (run / "fold.csv").read_bytes()
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="analyze",
            overrides=[
                "mode=oof",
                "level=volume",
                "launch=false",
                f"cv_dir={run}",
                f"paths.output_dir={tmp_path}/result",
            ],
        )
        report = analyze(cfg)
        assert report["results"]["prediction"]["accuracy"] == summary["oof_volume_acc"]
        assert Path(rows(tmp_path / "result/samples.csv")[0]["viewer"]).is_file()
        cfg.level = "slice"
        with pytest.raises(ValueError, match="slice labels"):
            analyze(cfg)
        opts = [
            f"cv_dir={run}",
            f"input_csv={run}/fold.csv",
            "model.net.output_size=2",
            "model.net.input_size=2352",
            f"output_file={tmp_path}/pred.csv",
            "folds=[A]",
        ]
        job = compose(config_name="inference", overrides=opts)
        assert len(checkpoint_paths(job)) == 1
        assert inference(job).shape == (10, 2)
        assert len(rows(tmp_path / "pred_volume.csv")) == 5
        (run / "fold.csv").write_text((run / "fold.csv").read_text().replace("V1", "V9"))
        with pytest.raises(ValueError, match="changed"):
            checkpoint_paths(job)
        with pytest.raises(ValueError, match="changed"):
            analyze(cfg)


def test_fold_csv_generation_and_protection(tmp_path):
    from source.dataset.components.manifest import check_groups, read_rows, write_rows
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


def test_volume_segmentation_reconstruction(tmp_path):
    import numpy as np
    from hydra import compose, initialize

    from source.analyze import analyze

    with initialize(version_base="1.3", config_path="../configs"):
        review = compose(
            config_name="analyze",
            overrides=[
                "launch=false",
                f"manifest={tmp_path}/masks.csv",
                f"paths.output_dir={tmp_path}/analysis",
            ],
        )
    from source.analysis.segmentation import mask_metrics

    a = np.zeros((3, 6, 7), dtype=np.uint8)
    a[0, 3, 3] = 1
    b = np.roll(a, 1, axis=0)
    metrics = mask_metrics(a, b, [2, 1, 1], 1)
    assert metrics["hd95"] == 2 and metrics["surface_dice"] == 0
    assert mask_metrics(a, a, [2, 1, 1], 0)["dice"] == 1
    assert mask_metrics(a, b * 0, None, 0)["hd95"] is None
    review.mode = "segmentation"
    review.level = "volume"
    review.cv_dir = None
    review.spacing = [2, 1, 1]
    for key, arr in [("mask", a), ("pred", b)]:
        np.save(tmp_path / f"{key}.npy", arr)
        for z, item in enumerate(arr):
            Image.fromarray(item).save(tmp_path / f"{key}{z}.png")
    csv_path = Path(review.manifest)
    csv_path.write_text("sample_id,fold,mask_path,prediction_path\nv,4,mask.npy,pred.npy\n")
    direct = analyze(review)
    csv_path.write_text(
        "sample_id,fold,volume_id,slice_id,mask_path,prediction_path\n"
        + "".join(f"s{z},4,v,{z},mask{z}.png,pred{z}.png\n" for z in [2, 0, 1])
    )
    assert analyze(review) == direct
    csv_path.write_text(csv_path.read_text().replace("s1,4,v,1", "s1,4,v,5"))
    with pytest.raises(ValueError, match="missing slices"):
        analyze(review)


@pytest.mark.parametrize("task", ["segmentation", "detection"])
def test_spatial_folds_and_inference(tmp_path, task):
    from hydra import compose, initialize

    from source.dataset.dataset import build_datasets

    manifest = tmp_path / "fold.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "filepath", "fold", "mask_path", "boxes", "labels"])
        for i in range(4):
            size = (64 + i, 64)
            image = Image.new("RGB", size)
            mask = Image.new("L", size)
            image.paste("white", (0, 0, 16, 16))
            mask.paste(1, (0, 0, 16, 16))
            image.save(tmp_path / f"{i}.png")
            mask.save(tmp_path / f"m{i}.png")
            writer.writerow(
                [
                    i,
                    f"{i}.png",
                    i % 2,
                    f"m{i}.png",
                    "[[0,0,16,16]]" if i < 2 else "[]",
                    "[1]" if i < 2 else "[]",
                ]
            )
    root = tmp_path / "run"
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train",
            return_hydra_config=True,
            overrides=[
                f"task={task}",
                "trainer=cpu",
                "epochs=1",
                "batch_size=2",
                "fold=1",
                "data.image_size=64",
                "transforms.horizontal_flip=1",
                f"data.fold_csv={manifest}",
                f"paths.output_dir={root}",
                "extras.print_config=false",
                "callbacks.model_summary.max_depth=0",
            ],
        )
        pred = compose(
            config_name="inference",
            overrides=[
                f"task={task}",
                "trainer=cpu",
                f"input_csv={manifest}",
                f"cv_dir={root}",
                f"output_file={tmp_path}/pred.csv",
            ],
        )
    HydraConfig().set_config(cfg)
    split = build_datasets(cfg.data, 1)
    image, target = split.train[0]
    assert image[0, 0, -1].item() == pytest.approx(1)
    assert split.valid[0][0][0, 0, 0].item() == pytest.approx(1)
    if task == "segmentation":
        assert target[0, -1] == 1 and target[0, 0] == 0
        before = split.fingerprint()
        Image.new("L", (66, 64)).save(tmp_path / "m2.png")
        assert split.fingerprint() != before
    else:
        assert target["boxes"].tolist() == [[48, 0, 64, 16]]
        assert split.train[1][1]["boxes"].shape == (0, 4)
    train(cfg)
    held = rows(root / "oof.csv")
    assert [row["sample_id"] for row in held] == ["1", "3"]
    assert len(inference(pred)) == 4
    for row in held + rows(tmp_path / "pred.csv"):
        if task == "segmentation":
            with Image.open(row["prediction_path"]) as mask:
                assert mask.size == (64 + int(row["sample_id"]), 64)
        else:
            assert len(json.loads(row["pred_boxes"])) == len(json.loads(row["pred_scores"]))


def test_spatial_metrics_and_box_contract():
    from source.dataset.components.spatial import boxes
    from source.engine.metrics import SegmentationMetrics, coco_scores

    truth = {"boxes": [[0, 0, 8, 9]], "labels": [1]}
    scores = coco_scores([({**truth, "scores": [1.0]}, truth)])
    assert scores == pytest.approx({"map": 1.0, "map50": 1.0})
    with pytest.raises(ValueError, match="out-of-bounds"):
        boxes({"boxes": "[[0,0,8,9]]", "labels": "[1]"}, (8, 8), 2)
    meter = SegmentationMetrics("cpu")
    y = torch.tensor([[[0, 1], [1, 1]]])
    meter.update(torch.tensor(0.0), torch.nn.functional.one_hot(y, 2).movedim(-1, 1), y)
    assert meter.compute() == {"loss": 0.0, "dice": 1.0, "iou": 1.0}
