"""Register YAML presets with Hydra without a directory for every config group."""

from pathlib import Path

from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parent


def _load(name):
    return OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / name))


PRESETS = _load("base.yaml")
PRESETS["groups"].update(_load("advanced.yaml"))
TRANSFORMS = _load("train.yaml")["transforms"]
GLOBAL_GROUPS = {"experiment", "debug", "hparams_search", "runtime"}


def register():
    store = ConfigStore.instance()
    PRESETS["inference"]["transforms"] = TRANSFORMS
    for key in ("gen_fold", "inference", "analyze"):
        store.store(name=key, node=PRESETS[key])
    for group, options in PRESETS["groups"].items():
        package = "_global_" if group in GLOBAL_GROUPS else None
        for name, config in options.items():
            store.store(group=group, name=name, node=config, package=package)


register()


def resolved_job(cfg):
    """Freeze the full job without the Hydra runtime for workers and snapshots."""
    job = OmegaConf.masked_copy(cfg, [key for key in cfg if key != "hydra"])
    return OmegaConf.to_container(job, resolve=True)


def resolved_fields(cfg, keys):
    """Resolve selected fields against the full config before dropping unneeded keys."""
    result = {}
    for key in keys:
        if key in cfg:
            value = cfg[key]
            result[key] = (
                OmegaConf.to_container(value, resolve=True)
                if OmegaConf.is_config(value)
                else value
            )
    return result
