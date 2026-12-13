"""Register YAML presets with Hydra without a directory for every config group."""

from pathlib import Path

import yaml
from hydra.core.config_store import ConfigStore

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
PRESETS = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8"))


TRANSFORMS = yaml.safe_load((CONFIG_DIR / "train.yaml").read_text(encoding="utf-8"))["transforms"]


def register():
    store = ConfigStore.instance()
    store.store(name="gen_fold", node=PRESETS["gen_fold"])
    for key in ("inference", "analyze"):
        PRESETS[key]["transforms"] = TRANSFORMS
        store.store(name=key, node=PRESETS[key])
    for group, options in PRESETS["groups"].items():
        package = (
            "_global_"
            if group in {"experiment", "task", "debug", "hparams_search", "runtime"}
            else None
        )
        for name, config in options.items():
            store.store(group=group, name=name, node=config, package=package)


register()
