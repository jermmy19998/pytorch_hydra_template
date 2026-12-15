"""Register YAML presets with Hydra without a directory for every config group."""

from pathlib import Path

from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parent


def _load(name):
    return OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / name))


PRESETS = _load("base.yaml")
TRAIN = _load("train.yaml")
PRESETS["groups"].update(TRAIN.pop("groups"))
TRANSFORMS = TRAIN["transforms"]

GLOBAL_GROUPS = {"experiment", "runtime"}

# Keep output naming and logging consistent across entry points.
STAMP = "${now:%Y%m%d_%H%M%S_%f}"
PRESETS["runtime"]["run_id"] = (
    STAMP
    + "_${oc.select:model.model_name,${hydra:runtime.choices.model}}_${hydra:runtime.choices.metric}"
    "_seed${seed}_lr${optimizer.lr}_bs${data.batch_size}"
)
HYDRA_DEFAULTS = {
    "defaults": [{"override hydra_logging": "colorlog"}, {"override job_logging": "colorlog"}],
    "run": {"dir": "${paths.log_dir}/${oc.select:run_id,${task_name}_" + STAMP + "}"},
    "sweep": {
        "dir": "${paths.log_dir}/sweep_" + STAMP,
        "subdir": "${hydra.job.num}_${oc.select:run_id," + STAMP + "}",
    },
    "job_logging": {
        "handlers": {"file": {"filename": "${hydra.runtime.output_dir}/${task_name}.log"}}
    },
}


def register():
    store = ConfigStore.instance()
    # Keep unselected presets out of resolved jobs and checkpoints.
    store.store(name="train_job", node=TRAIN)
    store.store(group="hydra", name="default", node=HYDRA_DEFAULTS)
    store.store(group="transforms", name="default", node=TRANSFORMS)
    for key in ("gen_fold", "export", "analyze"):
        if key not in PRESETS:
            continue
        config = PRESETS[key].copy()
        if key == "gen_fold":
            config["seed"] = TRAIN["seed"]
        if key != "analyze":
            config["defaults"] = [
                *config.get("defaults", ["_self_"]),
                {"override hydra/job_logging": "disabled"},
            ]
            config["hydra"] = {"run": {"dir": "."}, "output_subdir": None}
        store.store(name=key, node=config)
    groups = {key: {"default": PRESETS[key]} for key in ("data", "runtime", "paths", "extras")}
    for group, presets in PRESETS["groups"].items():
        groups.setdefault(group, {}).update(presets)
    for group, options in groups.items():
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
