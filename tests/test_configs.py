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
