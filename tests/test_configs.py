import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from configs import CONFIG_DIR, instantiate
from source.dataset.dataset import build_datasets


def test_train_config(cfg_train: DictConfig) -> None:
    """Tests the training configuration provided by the `cfg_train` pytest fixture."""
    assert cfg_train
    assert cfg_train.data
    assert cfg_train.model
    assert "task" not in cfg_train and "task" not in cfg_train.data
    assert cfg_train.trainer
    assert "oof" in cfg_train and "test" not in cfg_train

    HydraConfig().set_config(cfg_train)

    assert build_datasets(cfg_train.data, cfg_train.training.fold).valid
    instantiate(cfg_train.model)
    assert "_target_" not in cfg_train.trainer


def test_package_targets():
    """Check all shipped targets with Hydra without constructing the components."""

    def targets(node):
        if isinstance(node, dict):
            if "_target_" in node:
                yield node["_target_"]
            for value in node.values():
                yield from targets(value)
        elif isinstance(node, list):
            for value in node:
                yield from targets(value)

    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR)):
        for name in ("train", "gen_fold", "inference", "analyze", "export"):
            assert hydra.compose(config_name=name)
    for path in CONFIG_DIR.rglob("*.yaml"):
        for target in targets(OmegaConf.to_container(OmegaConf.load(path))):
            assert callable(instantiate({"_target_": target}, _partial_=True)), target


def test_nested_target_requires_approval():
    import pytest
    from hydra.errors import InstantiationException

    config = {
        "_target_": "albumentations.Compose",
        "transforms": [{"_target_": "torch.nn.ReLU"}],
    }
    with pytest.raises(InstantiationException, match="execution whitelist"):
        instantiate(config)


def test_native_training_defaults():
    with hydra.initialize(config_path="../configs"):
        default = hydra.compose(config_name="train")
        assert default.optimizer._target_ == "torch.optim.AdamW"
        assert default.optimizer.lr == 0.001
        assert default.optimizer.weight_decay == 0.01
        adam = hydra.compose(config_name="train", overrides=["optimizer=adam"])
        assert adam.optimizer.weight_decay == 0.0
        custom = hydra.compose(
            config_name="train", overrides=["optimizer=adam", "optimizer.weight_decay=0.005"]
        )
        assert custom.optimizer.weight_decay == 0.005
        assert {"lr", "batch_size", "workers", "num_workers"}.isdisjoint(default)
        assert default.scheduler._target_ == "timm.scheduler.create_scheduler_v2"
        assert default.scheduler.sched == "cosine"
        assert list(default.logger) == ["csv"]
        assert (
            hydra.compose(config_name="train", overrides=["logger=swanlab"]).logger.swanlab.mode
            == "offline"
        )
        assert default.model.model_name == "mobilenetv3_small_050"
        assert default.training.epochs == default.scheduler.T_max == 10
        assert "min_epochs" not in default.trainer and "max_epochs" not in default.trainer
        assert "extras" not in default
        inference = hydra.compose(config_name="inference")
        assert set(inference.trainer) == {"accelerator", "precision"}
        assert "optimizer" not in inference
        assert inference.transforms == default.transforms


def test_training_parameters_drive_components():
    import torch

    from source.utils.runtime import _training_args

    overrides = [
        "training.epochs=7",
        "training.lr=0.02",
        "training.weight_decay=0",
        "training.batch_size=16",
        "training.num_workers=2",
        "training.num_classes=4",
        "training.fold=03",
        "training.seed=0",
        "training.ema=true",
    ]
    legacy = [
        "epochs=7",
        "optimizer.lr=0.02",
        "optimizer.weight_decay=0",
        "data.batch_size=16",
        "workers=2",
        "num_classes=4",
        "fold=03",
        "seed=0",
        "ema=true",
    ]
    assert _training_args(overrides) == _training_args(legacy)
    with hydra.initialize(config_path="../configs"):
        job = hydra.compose(config_name="train", overrides=_training_args(overrides))
        assert set(job.training).isdisjoint(job)
        assert job.training.fold == "03" and job.training.seed == 0 and job.training.ema
        assert job.scheduler.T_max == 7 and job.model.num_classes == 4
        assert job.data.batch_size == 16 and job.data.num_workers == 2
        optimizer = instantiate(job.optimizer, params=torch.nn.Linear(2, 1).parameters())
        assert optimizer.param_groups[0]["weight_decay"] == 0
        assert optimizer.param_groups[0]["lr"] == 0.02
        adam = hydra.compose(
            config_name="train", overrides=["optimizer=adam", "training.weight_decay=0.005"]
        )
        assert adam.optimizer.weight_decay == 0.005


def test_config_tree_optional_logger(caplog, capsys):
    from source.utils.console import print_config_tree

    with hydra.initialize(config_path="../configs"):
        print_config_tree(
            hydra.compose(config_name="train", overrides=["run_id=test", "logger=[]"])
        )
        assert "logger" not in capsys.readouterr().out
        assert "Field 'logger' not found" not in caplog.text

        print_config_tree(
            hydra.compose(config_name="train", overrides=["run_id=test", "logger=csv"])
        )
        output = capsys.readouterr().out
        assert "logger" in output and "CSVLogger" in output


def test_image_defaults_and_optional_normalization():
    import numpy as np
    import torch

    from source.dataset.transforms import train_transform, valid_transform

    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR)):
        for name in ("train", "inference"):
            job = hydra.compose(config_name=name, overrides=["data=images"])
            assert job.data.transforms.normalize._target_ == "albumentations.ToFloat"
            mnist = hydra.compose(config_name=name, overrides=["transforms=mnist"])
            image = np.full((28, 28), 255, dtype=np.uint8)
            for build in (train_transform, valid_transform):
                x = build(mnist.data.transforms)(image=image)["image"]
                torch.testing.assert_close(x, torch.full_like(x, (1 - 0.1307) / 0.3081))
        analyze = hydra.compose(config_name="analyze")
        assert analyze.indexed_dataset == job.data.indexed_dataset


def test_shared_job_settings():
    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR)):
        train = hydra.compose(config_name="train", overrides=["logger=[swanlab,wandb]"])
        inference = hydra.compose(config_name="inference")
        export = hydra.compose(config_name="export")
        assert train.model == inference.model == export.model
        for key in ("batch_size", "num_workers", "data_dir"):
            assert train.data[key] == inference.data[key]
        for key in ("accelerator", "precision"):
            assert train.trainer[key] == inference.trainer[key]
        assert train.data.data_dir == hydra.compose(config_name="gen_fold").data_dir
        assert train.logger.swanlab.project == train.logger.wandb.project == train.project_name
        assert train.training.num_classes == inference.num_classes == export.num_classes
        plateau = hydra.compose(config_name="train", overrides=["scheduler=plateau"])
        for key in ("warmup_epochs", "warmup_lr", "min_lr"):
            assert train.scheduler[key] == plateau.scheduler[key]
        assert "scheduler" not in hydra.compose(config_name="train", overrides=["~scheduler"])


def test_input_settings_follow_the_selected_data():
    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR)):
        settings = ["data.in_chans=3", "data.image_size=[32,48]"]
        for name in ("train", "inference", "export"):
            classes = "training.num_classes=7" if name == "train" else "num_classes=7"
            job = hydra.compose(config_name=name, overrides=[classes, *settings])
            assert job.model.in_chans == 3 and job.model.num_classes == 7
            dense = hydra.compose(config_name=name, overrides=[classes, *settings, "model=dense"])
            assert dense.model.input_size == 3 * 32 * 48 and dense.model.output_size == 7
        assert job.shape == [3, 32, 48]
        assert hydra.compose(config_name="export", overrides=["shape=[1,12,16]"]).shape == [
            1,
            12,
            16,
        ]


def test_training_presets_only_compose_selected_options():
    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR)):
        cfg = hydra.compose(
            config_name="train",
            overrides=[
                "model=dense",
                "trainer.accelerator=cpu",
                "optimizer=adamw",
                "scheduler=cosine",
                "training.epochs=9",
                "metric=accuracy",
                "callbacks=[]",
            ],
        )
        for name in ("inference", "export"):
            assert hydra.compose(config_name=name, overrides=["model=dense"]).model == cfg.model
    assert "groups" not in cfg
    assert "model_name" not in cfg.model
    assert cfg.trainer.accelerator == "cpu"
    assert cfg.optimizer._target_ == "torch.optim.AdamW"
    assert cfg.scheduler.T_max == 9
    assert cfg.metric.monitor == "val/acc"
    assert "callbacks" not in cfg


def test_accuracy_and_loss_config():
    from torch.nn import CrossEntropyLoss
    from torchmetrics.classification import MulticlassAccuracy

    from source.engine.loss import build_loss
    from source.engine.metrics import metric

    with hydra.initialize(config_path="../configs"):
        job = hydra.compose(config_name="train", overrides=["loss.label_smoothing=0.1"])
    assert job.metric.monitor == "val/acc"
    assert job.callbacks.model_checkpoint.mode == "max"
    assert job.callbacks.early_stopping.mode == "max"
    criterion = build_loss(job.loss, "cpu")
    assert isinstance(criterion, CrossEntropyLoss)
    assert criterion.label_smoothing == 0.1
    train = metric(job.metric, distributed=True)
    valid = metric(job.metric)
    assert isinstance(train, MulticlassAccuracy) and train.average == "micro"
    assert train.sync_on_compute and not valid.sync_on_compute
    assert train is not valid


def test_model_selection_keeps_training_settings():
    with hydra.initialize(config_path="../configs"):
        base = hydra.compose(config_name="train")
        job = hydra.compose(config_name="train", overrides=["model=resnet18"])
        assert job.model.model_name == "resnet18" and job.model.pretrained
        for key in ("optimizer", "scheduler", "logger", "training", "data"):
            assert job[key] == base[key]

        job = hydra.compose(
            config_name="train",
            overrides=[
                "model=resnet18",
                "logger=csv",
                "training.fold=1",
                "training.epochs=3",
                "training.lr=0.0005",
            ],
        )
        assert list(job.logger) == ["csv"]
        assert job.training.fold == 1 and job.scheduler.T_max == 3
        assert job.optimizer.lr == 0.0005


def test_export_does_not_create_hydra_output_directories():
    with hydra.initialize(config_path="../configs"):
        cfg = hydra.compose(config_name="export", return_hydra_config=True)
        assert cfg.hydra.run.dir == "."
        assert cfg.hydra.output_subdir is None
        assert cfg.hydra.runtime.choices["hydra/job_logging"] == "disabled"


def test_gen_fold_logs_to_console_and_file(tmp_path):
    import subprocess
    import sys

    source = tmp_path / "input.csv"
    source.write_text("sample_id\n0\n1\n2\n3\n")
    result = subprocess.run(
        [
            sys.executable,
            "source/gen_fold.py",
            f"input={source}",
            f"paths.log_dir={tmp_path}/logs",
            "num_folds=2",
            "seed=0",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    (log_file,) = (tmp_path / "logs").glob("gen_fold_*/gen_fold.log")
    output = tmp_path / "fold.csv"
    assert output.is_file()
    for message in (result.stdout, log_file.read_text()):
        assert "strategy=kfold | folds=2 | seed=0" in message
        assert f"Saved {output} | 4 samples | counts={{1: 2, 2: 2}}" in message


def test_device_overrides_and_callback_presets():
    with hydra.initialize(config_path="../configs"):
        default = hydra.compose(config_name="train")
        trainer = OmegaConf.to_container(default.trainer)
        assert trainer["accelerator"] == "auto" and trainer["precision"] == 32
        inference = hydra.compose(config_name="inference")
        assert inference.trainer == {"accelerator": "auto", "precision": 32}
        for device in ("cpu", "gpu", "mps"):
            job = hydra.compose(config_name="train", overrides=[f"trainer.accelerator={device}"])
            assert OmegaConf.to_container(job.trainer) == {**trainer, "accelerator": device}

        assert "display" not in default
        names = ["early_stopping", "model_checkpoint"]
        assert list(default.callbacks) == names
        for name in names:
            job = hydra.compose(config_name="train", overrides=[f"callbacks={name}"])
            assert list(job.callbacks) == [name]
            assert job.callbacks[name] == default.callbacks[name]

        job = hydra.compose(config_name="train", overrides=["logger=[]"])
        assert "display" not in job and "logger" not in job
        assert job.callbacks == default.callbacks


def test_training_warning_filter_is_scoped():
    import warnings

    from source.utils.runtime import training_cli

    def warn():
        warnings.warn("training warning", UserWarning)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        training_cli(warn)()
        assert not caught
        warn()
        assert len(caught) == 1


def test_logger_shorthand(monkeypatch):
    import sys

    from source.utils.runtime import training_cli

    entry = training_cli(lambda: sys.argv[1:])
    monkeypatch.setattr(sys, "argv", ["train", "logger=csv,swanlab", "fold=0,3"])
    assert entry() == ["logger=[csv,swanlab]", "training.fold=[0,3]"]
    assert sys.argv == ["train", "logger=csv,swanlab", "fold=0,3"]
    monkeypatch.setattr(sys, "argv", ["train", "-m", "logger=csv,swanlab"])
    assert entry() == ["-m", "logger=csv,swanlab"]


def test_training_cli_uses_one_value_per_parameter():
    import pytest

    from source.utils.runtime import _training_args

    args = _training_args(["lr=0.01", "num_workers=3", "batch_size=16", "optimizer=adam"])
    with hydra.initialize(config_path="../configs"):
        job = hydra.compose(config_name="train", overrides=args)
        assert job.optimizer.lr == 0.01
        assert job.data.batch_size == 16 and job.data.num_workers == 3
    assert _training_args(["workers=2", "-m", "lr=0.1,0.2"]) == [
        "training.num_workers=2",
        "-m",
        "training.lr=0.1,0.2",
    ]
    with pytest.raises(SystemExit, match="training.lr"):
        _training_args(["optimizer.lr=0.01", "lr=0.1"])


def test_training_reference_covers_presets_in_both_readmes():
    """Check the documented fields without storing documentation in Hydra presets."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    references = [
        re.findall(r"```text\n(.*?)\n```", (root / name).read_text(encoding="utf-8"), re.DOTALL)
        for name in ("README.md", "README.zh-CN.md")
    ]
    assert references[0] == references[1]
    help_text = "\n".join(references[0])
    presets = next(section for section in references[0] if "mobilenetv3_small_050 (timm)" in section)

    def check_fields(node, prefix):
        for key, value in node.items():
            if key in {"defaults", "_target_", "hydra"}:
                continue
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                check_fields(value, path + ".")
            else:
                assert path in help_text, path

    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR)):
        train = hydra.compose(config_name="train")
        assert "help" not in train and "task" not in train
        check_fields(OmegaConf.to_container(train), "")
        for entry in OmegaConf.load(CONFIG_DIR / "train.yaml").defaults:
            if isinstance(entry, str) or "hydra" in entry:
                continue
            group = next(iter(entry))
            for name in OmegaConf.load(CONFIG_DIR / group / f"{group}.yaml"):
                if name == "_shared_":
                    continue
                assert name in presets
                job = hydra.compose(config_name="train", overrides=[f"{group}={name}"])
                check_fields(OmegaConf.to_container(job), "")


def test_one_yaml_per_group_and_one_seed():
    import re

    assert list(CONFIG_DIR.glob("*.yaml")) == [CONFIG_DIR / "train.yaml"]
    for folder in CONFIG_DIR.iterdir():
        if folder.is_dir() and folder.name != "__pycache__":
            assert list(folder.glob("*.yaml")) == [folder / f"{folder.name}.yaml"]
    seeds = [
        path
        for path in CONFIG_DIR.rglob("*.yaml")
        for _ in re.finditer(r"^\s*seed:", path.read_text(), re.MULTILINE)
    ]
    assert seeds == [CONFIG_DIR / "train.yaml"]


def test_generate_folds_from_config(tmp_path):
    import pytest
    from hydra.errors import ConfigCompositionException

    from source.dataset.io import read_rows
    from source.gen_fold import main

    source = tmp_path / "samples.csv"
    source.write_text("id\n" + "".join(f"{i}\n" for i in range(20)))
    with hydra.initialize(config_path="../configs"):
        cfg = hydra.compose(
            config_name="gen_fold",
            overrides=[
                f"input={source}",
                f"data_dir={tmp_path}",
                "columns.sample_id=id",
                "num_folds=4",
                "seed=0",
            ],
        )
        with pytest.raises(ConfigCompositionException):
            hydra.compose(config_name="gen_fold", overrides=["start=0"])
    main(cfg)
    output = tmp_path / "fold.csv"
    original = output.read_bytes()
    assert original.startswith(b"id,fold\n")
    assert {r["fold"] for r in read_rows(output, cfg.columns).values()} == {1, 2, 3, 4}
    with pytest.raises(FileExistsError):
        main(cfg)
    cfg.overwrite = True
    main(cfg)
    assert output.read_bytes() == original
    cfg.output = str(source)
    with pytest.raises(ValueError, match="Never overwrite"):
        main(cfg)


def test_fold_csv_appends_only_fold(tmp_path):
    import csv

    from source.dataset.io import training_rows
    from source.gen_fold import main

    source = tmp_path / "train.csv"
    records = [
        ["image", "label", "note"],
        *[[f"./imgs/{i:03}.png", str(i % 2), " a,b "] for i in range(12)],
    ]
    with source.open("w", newline="", encoding="utf-8-sig") as stream:
        csv.writer(stream).writerows(records)
    before = source.read_bytes()
    with hydra.initialize(config_path="../configs"):
        cfg = hydra.compose(
            config_name="gen_fold",
            overrides=[
                f"input={source}",
                "columns.filepath=image",
                "columns.target=label",
                "num_folds=3",
            ],
        )
    main(cfg)
    output = tmp_path / "fold.csv"
    with output.open(newline="") as stream:
        header, *rows = csv.reader(stream)
    assert source.read_bytes() == before
    assert header == [*records[0], "fold"]
    assert [row[:-1] for row in rows] == records[1:]
    assert {row[-1] for row in rows} == {"1", "2", "3"}
    parsed = training_rows({"fold_csv": str(output), "columns": cfg.columns})
    assert [r["fold"] for r in parsed.values()] == [int(r[-1]) for r in rows]
    assert parsed["./imgs/000.png"]["filepath"] == str(tmp_path / "imgs/000.png")


def test_shared_fold_defaults():
    with hydra.initialize(config_path="../configs"):
        train = hydra.compose(config_name="train")
        assert "seed" not in train.data
        generator = hydra.compose(config_name="gen_fold")
        assert (
            train.training.seed
            == generator.seed
            == OmegaConf.load(CONFIG_DIR / "train.yaml").training.seed
        )
        assert "seed" not in train.gen_fold
        assert generator.num_folds == train.gen_fold.num_folds
        assert generator.strategy == train.gen_fold.strategy
        inference = hydra.compose(config_name="inference")
        assert train.data.columns == inference.data.columns == generator.columns
        assert train.data.indexed_dataset == generator.indexed_dataset
        assert "trainer" not in generator
        assert hydra.compose(config_name="train", overrides=["training.seed=0"]).training.seed == 0
        assert hydra.compose(config_name="gen_fold", overrides=["seed=0"]).seed == 0


def test_keep_existing_fold_alias(tmp_path):
    from source.gen_fold import main

    source = tmp_path / "input.csv"
    source.write_text("sample_id,cv\n0001,03\n0002,2\n")
    with hydra.initialize(config_path="../configs"):
        job = hydra.compose(
            config_name="gen_fold",
            overrides=[f"input={source}", "columns.fold=cv", "strategy=keep"],
        )
    main(job)
    assert (tmp_path / "fold.csv").read_bytes() == source.read_bytes()


def test_input_manifest_hard_link_is_protected(tmp_path):
    import pytest

    from source.gen_fold import main

    source = tmp_path / "input.csv"
    source.write_text("sample_id\na\nb\n")
    output = tmp_path / "fold.csv"
    output.hardlink_to(source)
    with hydra.initialize(config_path="../configs"):
        cfg = hydra.compose(
            config_name="gen_fold", overrides=[f"input={source}", "overwrite=true", "num_folds=2"]
        )
    with pytest.raises(ValueError, match="Never overwrite"):
        main(cfg)


def test_genfold_rebases_relative_image_paths(tmp_path):
    from source.dataset.io import read_rows
    from source.gen_fold import main

    source = tmp_path / "train.csv"
    output = tmp_path / "splits/fold.csv"
    source.write_text("image\nimages/a.png\nimages/b.png\n")
    with hydra.initialize(config_path="../configs"):
        job = hydra.compose(
            config_name="gen_fold",
            overrides=[
                f"input={source}",
                f"output={output}",
                "columns.filepath=image",
                "num_folds=2",
            ],
        )
    main(job)
    rows = read_rows(output, job.columns)
    assert [r["filepath"] for r in rows.values()] == [
        str(tmp_path / f"images/{name}.png") for name in "ab"
    ]
