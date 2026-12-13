import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from source.utils.builders import build_data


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

    build_data(cfg_train.data)
    hydra.utils.instantiate(cfg_train.model)
    assert "_target_" not in cfg_train.trainer
    assert cfg_train.trainer.devices == 1


def test_package_targets():
    """Resolve every local Hydra target, including optional SDK adapters, without starting them."""
    from importlib import import_module, resources

    import yaml

    def targets(node):
        if isinstance(node, dict):
            if "_target_" in node:
                yield node["_target_"]
            for value in node.values():
                yield from targets(value)
        elif isinstance(node, list):
            for value in node:
                yield from targets(value)

    configs = resources.files("configs")
    for entry in ("train.yaml", "inference.yaml"):
        assert configs.joinpath(entry).is_file()
    for group in ("callbacks", "data", "model", "logger"):
        files = [f for f in configs.joinpath(group).iterdir() if f.name.endswith(".yaml")]
        assert files, group
        for file in files:
            for target in targets(yaml.safe_load(file.read_text(encoding="utf-8"))):
                if target.startswith("torch."):
                    continue
                module, _, name = target.rpartition(".")
                assert module.startswith("source."), (file, target)
                assert callable(getattr(import_module(module), name)), (file, target)


def test_logger_shorthand(monkeypatch):
    import sys

    from source.engine.distributed import distributed_cli

    monkeypatch.setenv("WORLD_SIZE", "1")
    entry = distributed_cli(lambda: sys.argv[1:], worker=None)
    monkeypatch.setattr(sys, "argv", ["train", "logger=csv,swanlab", "fold=0,3"])
    assert entry() == ["logger=[csv,swanlab]", "data.folds=[0,3]"]
    monkeypatch.setattr(sys, "argv", ["train", "-m", "logger=csv,swanlab"])
    assert entry() == ["-m", "logger=csv,swanlab"]


def test_train_help_covers_presets_and_matches_readmes():
    """Keep the CLI reference in sync with shipped config keys and both READMEs."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    configs = root / "configs"
    train = yaml.safe_load((configs / "train.yaml").read_text(encoding="utf-8"))
    help_text = train["hydra"]["help"]["template"]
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
    for file in configs.glob("*/*.yaml"):
        group = file.parent.name
        if group in {"local", "hydra"}:
            continue
        assert file.stem in presets
        source = file.read_text(encoding="utf-8")
        prefix = "" if "@package _global_" in source else group + "."
        check_fields(yaml.safe_load(source) or {}, prefix)
    for name in ("README.md", "README.zh-CN.md"):
        readme = (root / name).read_text(encoding="utf-8")
        for section in help_text.split("\n[")[1:]:
            assert section.split("]\n", 1)[1].rstrip() in readme
