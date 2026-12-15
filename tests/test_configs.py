import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import call as initialize
from omegaconf import DictConfig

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

    assert build_datasets(cfg_train.data, cfg_train.fold).valid
    initialize(cfg_train.model)
    assert "_target_" not in cfg_train.trainer


def test_package_targets():
    """Resolve every local Hydra target, including optional SDK adapters, without starting them."""
    from importlib import import_module

    from configs import CONFIG_DIR, PRESETS

    def targets(node):
        if isinstance(node, dict):
            if "_target_" in node:
                yield node["_target_"]
            for value in node.values():
                yield from targets(value)
        elif isinstance(node, list):
            for value in node:
                yield from targets(value)

    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        for name in ("train_job", "gen_fold", "inference", "analyze", "export"):
            assert hydra.compose(config_name=name)
    for target in targets(PRESETS):
        if target.startswith("source."):
            module, _, name = target.rpartition(".")
            assert callable(getattr(import_module(module), name)), target


def test_training_presets_only_compose_selected_options():
    from configs import CONFIG_DIR

    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = hydra.compose(
            config_name="train_job",
            overrides=[
                "model=dense",
                "trainer=cpu",
                "optimizer=adamw",
                "scheduler=cosine",
                "epochs=9",
                "metric=loss",
                "callbacks=none",
            ],
        )
        for name in ("inference", "export"):
            assert hydra.compose(config_name=name, overrides=["model=dense"]).model == cfg.model
    assert "groups" not in cfg
    assert "model_name" not in cfg.model
    assert cfg.trainer.accelerator == "cpu"
    assert cfg.optimizer._target_ == "torch.optim.AdamW"
    assert cfg.scheduler.T_max == 9
    assert cfg.metric.monitor == "val/loss"
    assert not cfg.callbacks


def test_logger_shorthand(monkeypatch):
    import sys

    from source.utils.runtime import training_cli

    entry = training_cli(lambda: sys.argv[1:])
    monkeypatch.setattr(sys, "argv", ["train", "logger=csv,swanlab", "fold=0,3"])
    assert entry() == ["logger=[csv,swanlab]", "fold=[0,3]"]
    monkeypatch.setattr(sys, "argv", ["train", "-m", "logger=csv,swanlab"])
    assert entry() == ["-m", "logger=csv,swanlab"]


def test_training_reference_covers_presets_in_both_readmes():
    """Check the documented fields without storing documentation in Hydra presets."""
    import re
    from pathlib import Path

    import yaml

    from configs import GLOBAL_GROUPS

    root = Path(__file__).resolve().parents[1]
    configs = root / "configs"
    train = yaml.safe_load((configs / "train.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((configs / "base.yaml").read_text(encoding="utf-8"))
    groups = {**base["groups"], **train.pop("groups")}
    assert "help" not in groups and "task" not in groups
    references = [
        re.findall(r"```text\n(.*?)\n```", (root / name).read_text(encoding="utf-8"), re.DOTALL)
        for name in ("README.md", "README.zh-CN.md")
    ]
    assert references[0] == references[1]
    help_text = "\n".join(references[0])
    presets = next(section for section in references[0] if "volume (3D)" in section)

    def check_fields(node, prefix):
        for key, value in node.items():
            if key in {"defaults", "_target_", "hydra"}:
                continue
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                check_fields(value, path + ".")
            else:
                assert path in help_text, path

    check_fields(train, "")
    for key in ("data", "paths", "extras"):
        check_fields(base[key], key + ".")
    check_fields(base["runtime"], "")
    for group, options in groups.items():
        prefix = "" if group in GLOBAL_GROUPS else group + "."
        for name, config in options.items():
            assert name in presets
            check_fields(config, prefix)


def test_generate_folds_from_config(tmp_path):
    import pytest
    from hydra.errors import ConfigCompositionException

    from source.dataset.io import read_rows
    from source.gen_fold import main

    source = tmp_path / "samples.csv"
    source.write_text("id\n" + "".join(f"{i}\n" for i in range(20)))
    with hydra.initialize(version_base="1.3", config_path="../configs"):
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
    with hydra.initialize(version_base="1.3", config_path="../configs"):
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


def test_shared_seed():
    from configs import TRAIN

    with hydra.initialize(version_base="1.3", config_path="../configs"):
        train = hydra.compose(config_name="train_job", overrides=["experiment=example"])
        assert "seed" not in train.data
        assert train.seed == hydra.compose(config_name="gen_fold").seed == TRAIN["seed"]
        for name in ("train_job", "gen_fold"):
            assert hydra.compose(config_name=name, overrides=["seed=0"]).seed == 0
