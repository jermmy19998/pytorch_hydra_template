"""Shared object construction for training and standalone evaluation."""

from contextlib import ExitStack

import hydra
import torch.distributed as dist

from src.utils import instantiate_callbacks, instantiate_loggers, log_hyperparameters

from .distributed import seed_everything


def execute(cfg):
    rank = dist.get_rank() if dist.is_initialized() else 0
    if cfg.get("seed") is not None:
        seed_everything(cfg.seed + rank)
    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    callbacks = instantiate_callbacks(cfg.get("callbacks"))
    with ExitStack() as stack:
        loggers = []
        if not rank and not cfg.trainer.get("fast_dev_run"):
            loggers = instantiate_loggers(cfg.get("logger"), stack)
        trainer = hydra.utils.instantiate(cfg.trainer, _partial_=True)(
            callbacks=callbacks, logger=loggers
        )
        objects = {
            "cfg": cfg,
            "datamodule": datamodule,
            "model": model,
            "callbacks": callbacks,
            "logger": loggers,
            "trainer": trainer,
        }
        if loggers:
            log_hyperparameters(objects)
        path = cfg.get("ckpt_path")
        if cfg.get("train", False):
            trainer.fit(model, datamodule, path)
            cb = trainer.checkpoint_callback
            path = cb.best_model_path if cb else None
        if cfg.get("test", True):
            if trainer.world_size > 1:
                paths = [path]
                dist.broadcast_object_list(paths, src=0)
                path = paths[0]
            trainer.test(model, datamodule, path)
        return trainer.callback_metrics.copy(), objects
