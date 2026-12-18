"""Paths and serialization for native Hydra configurations."""

import os
from functools import partial
from math import prod
from pathlib import Path

import hydra.utils
from dotenv import load_dotenv
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CONFIG_DIR.parent
if (PROJECT_ROOT / ".project-root").is_file():
    os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)
    load_dotenv(PROJECT_ROOT / ".env")
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))

# Keep permissions in trusted Python, independent of the YAML being composed.
EXECUTION_WHITELIST = (
    "colorlog.ColoredFormatter",
    "source.utils.console.JobFormatter",
    "source.dataset.dataset.FoldDataset",
    "torch.utils.data.DataLoader",
    "torchvision.datasets.MNIST",
    "albumentations.*",
    "timm.create_model",
    "timm.models.*",
    "source.models.model.*",
    "torch.optim.Adam",
    "torch.optim.AdamW",
    "timm.scheduler.create_scheduler_v2",
    "torch.nn.CrossEntropyLoss",
    "torch.nn.MultiMarginLoss",
    "torch.nn.modules.loss.*",
    "torch.nn.Identity",
    "torch.nn.modules.linear.Identity",
    "torchmetrics.classification.*",
    "grayai.callbacks.EarlyStopping",
    "grayai.callbacks.SaveCheckpoint",
    "grayai.callbacks.CSVLogger",
    "grayai.callbacks.SwanLabLogger",
    "grayai.callbacks.WandBLogger",
)

# Direct Python calls and spawned workers may run outside @hydra.main.
instantiate = partial(hydra.utils.instantiate, _execution_whitelist_=EXECUTION_WHITELIST)


def resolved_job(config):
    """Freeze the full job without the Hydra runtime for workers and snapshots."""
    job = OmegaConf.masked_copy(config, [key for key in config if key != "hydra"])
    return OmegaConf.to_container(job, resolve=True)


def resolved_fields(config, keys):
    """Resolve selected fields against the full config before dropping unneeded keys."""
    result = {}
    for key in keys:
        if key in config:
            value = config[key]
            result[key] = (
                OmegaConf.to_container(value, resolve=True)
                if OmegaConf.is_config(value)
                else value
            )
    return result


def _input_shape(channels, size, kind="2d"):
    if size is None:
        return None
    if isinstance(size, int):
        size = [size] * (3 if kind == "3d" else 2)
    return [channels, *size]


def _flat_size(channels, size):
    if size is None:
        raise ValueError("Set model.input_size when data.image_size is null")
    return prod(_input_shape(channels, size))


OmegaConf.register_resolver(
    "cv.default", lambda value, default: default if value is None else value, replace=True
)
OmegaConf.register_resolver("cv.shape", _input_shape, replace=True)
OmegaConf.register_resolver("cv.flat_size", _flat_size, replace=True)


def _register_configs():
    """Expose named YAML presets and share only the training settings each job uses."""
    store = ConfigStore.instance()
    train = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "train.yaml"))
    training = train["training"]
    selected = {
        k: v for entry in train["defaults"] if isinstance(entry, dict) for k, v in entry.items()
    }

    for path in sorted(CONFIG_DIR.glob("*/*.yaml")):
        group = path.parent.name
        if group in ("schema", "jobs"):
            continue
        choices = OmegaConf.to_container(OmegaConf.load(path))
        shared = choices.pop("_shared_", {})
        for name, node in choices.items():
            node = {**shared, **node}
            if group in ("callbacks", "logger"):
                node = {name: node}
            store.store(group=group, name=name, node=node)

    jobs = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "jobs/jobs.yaml"))
    runtime = [{"paths": selected["paths"]}, {"hydra": selected["hydra"]}]
    jobs["gen_fold"] = {
        "defaults": ["schema/schema@_global_", *runtime, "_self_"],
        "task_name": "gen_fold",
        **train["gen_fold"],
        "seed": training["seed"],
    }
    jobs["analyze"]["defaults"] = ["schema/schema@_global_", *runtime, "_self_"]
    model = {"model": selected["model"]}
    jobs["inference"].update(
        defaults=[
            {"data": selected["data"]},
            {"transforms": selected["transforms"]},
            model,
            *runtime,
            "_self_",
        ],
        num_classes=training["num_classes"],
        batch_size=training["batch_size"],
        num_workers=training["num_workers"],
        trainer={key: train["trainer"][key] for key in ("accelerator", "precision")},
    )
    data = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "data/data.yaml"))[selected["data"]]
    jobs["export"].update(
        defaults=[model, {"hydra": "cli"}, "_self_"],
        num_classes=training["num_classes"],
        data={key: data[key] for key in ("in_chans", "image_size", "input_type")},
    )
    for name, job in jobs.items():
        store.store(name=name, node=job)
    return selected, training


_DEFAULTS, _TRAINING = _register_configs()
DEFAULT_NUM_CLASSES = _TRAINING["num_classes"]
TRAINING_KEYS = frozenset(_TRAINING)


def default_preset(group):
    """Use the training selection in direct Python calls outside Hydra."""
    choices = OmegaConf.load(CONFIG_DIR / group / f"{group}.yaml")
    return OmegaConf.merge(choices.get("_shared_", {}), choices[_DEFAULTS[group]])
