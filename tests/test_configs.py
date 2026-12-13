import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from source.dataset.dataset import build_datasets


def test_train_config(cfg_train: DictConfig) -> None:
    """Tests the training configuration provided by the `cfg_train` pytest fixture.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    assert cfg_train
    assert cfg_train.data
    assert cfg_train.model
    assert cfg_train.trainer
    assert "oof" in cfg_train and "test" not in cfg_train

    HydraConfig().set_config(cfg_train)

    assert build_datasets(cfg_train.data, cfg_train.fold).valid
    hydra.utils.instantiate(cfg_train.model)
    assert "_target_" not in cfg_train.trainer
    assert cfg_train.trainer.devices == 1


def test_package_targets():
    """Resolve every local Hydra target, including optional SDK adapters, without starting them."""
    from importlib import import_module

    from source.config import CONFIG_DIR, PRESETS

    def targets(node):
        if isinstance(node, dict):
            if "_target_" in node:
                yield node["_target_"]
            for value in node.values():
                yield from targets(value)
        elif isinstance(node, list):
            for value in node:
                yield from targets(value)

    assert {p.name for p in CONFIG_DIR.glob("*.yaml")} == {"base.yaml", "train.yaml"}
    for target in targets(PRESETS):
        if target.startswith("source."):
            module, _, name = target.rpartition(".")
            assert callable(getattr(import_module(module), name)), target


def test_logger_shorthand(monkeypatch):
    import sys

    from source.engine.distributed import distributed_cli

    monkeypatch.setenv("WORLD_SIZE", "1")
    entry = distributed_cli(lambda: sys.argv[1:], worker=None)
    monkeypatch.setattr(sys, "argv", ["train", "logger=csv,swanlab", "fold=0,3"])
    assert entry() == ["logger=[csv,swanlab]", "fold=[0,3]"]
    monkeypatch.setattr(sys, "argv", ["train", "-m", "logger=csv,swanlab"])
    assert entry() == ["-m", "logger=csv,swanlab"]


def test_train_help_covers_presets_and_matches_readmes():
    """Keep the CLI reference in sync with shipped config keys and both READMEs."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    configs = root / "configs"
    train = yaml.safe_load((configs / "train.yaml").read_text(encoding="utf-8"))
    groups = yaml.safe_load((configs / "base.yaml").read_text(encoding="utf-8"))["groups"]
    help_text = groups["help"]["train"]["template"]
    presets = help_text.split("[Run and folds]")[0]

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
    for group, options in groups.items():
        if group in {"hydra", "help"}:
            continue
        prefix = (
            ""
            if group in {"runtime", "task", "debug", "experiment", "hparams_search"}
            else group + "."
        )
        for name, config in options.items():
            assert name in presets
            check_fields(config, prefix)
    for name in ("README.md", "README.zh-CN.md"):
        readme = (root / name).read_text(encoding="utf-8")
        for section in help_text.split("\n[")[1:]:
            assert section.split("]\n", 1)[1].rstrip() in readme


def test_generate_folds_from_config(tmp_path):
    import pytest
    from hydra.errors import ConfigCompositionException

    from source.dataset.components.manifest import read_rows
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
    assert {r["fold"] for r in read_rows(output).values()} == {1, 2, 3, 4}
    with pytest.raises(FileExistsError):
        main(cfg)
    cfg.overwrite = True
    main(cfg)
    assert output.read_bytes() == original
    cfg.output = str(source)
    with pytest.raises(ValueError, match="Never overwrite"):
        main(cfg)
