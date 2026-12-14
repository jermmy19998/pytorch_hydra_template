"""Register YAML presets with Hydra without a directory for every config group."""

from pathlib import Path

import yaml
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _load(name):
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


PRESETS = _load("base.yaml")
TRANSFORMS = _load("train.yaml")["transforms"]
GLOBAL_GROUPS = {"experiment", "task", "debug", "hparams_search", "runtime"}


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


def get_metric_value(metric_dict, metric_name):
    if not metric_name:
        return None
    if metric_name not in metric_dict:
        raise KeyError(f"Metric value not found: {metric_name}. Check optimized_metric.")
    return metric_dict[metric_name].item()
