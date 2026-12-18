import logging
from pathlib import Path

from grayai.utils import log_config
from omegaconf import OmegaConf

from source.utils.logging import redact


class JobFormatter(logging.Formatter):
    def format(self, record):
        if record.name == "grayai.callbacks.logging":
            return record.getMessage()
        return super().format(record)


def job_log_handler():
    """Find the Hydra job log, not third-party or test capture handlers."""
    return next(
        (
            h
            for h in logging.getLogger().handlers
            if isinstance(h, logging.FileHandler) and h.name == "file"
        ),
        None,
    )


def print_config_tree(config, *, resolve=False, save_to_file=False):
    """Let GrayAI render the job once for Hydra and the optional configuration log."""
    job = OmegaConf.masked_copy(config, [key for key in config if key != "hydra"])
    values = redact(OmegaConf.to_container(job, resolve=resolve))
    if not save_to_file:
        log_config(values)
        return
    logger = logging.getLogger("grayai.snapshot")
    path = Path(config.paths.output_dir) / "config_tree.log"
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    previous = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        log_config(values)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)
        handler.close()
