import hydra
from omegaconf import DictConfig


def _instances(config):
    if not config:
        return
    if not isinstance(config, DictConfig):
        raise TypeError("Expected a Hydra config group")
    for item in config.values():
        if isinstance(item, DictConfig) and "_target_" in item:
            yield hydra.utils.instantiate(item, _convert_="all")


def instantiate_callbacks(callbacks_cfg):
    return list(_instances(callbacks_cfg))


def instantiate_loggers(logger_cfg, stack=None):
    loggers = []
    for logger in _instances(logger_cfg):
        if stack is not None:
            stack.callback(logger.close)
        loggers.append(logger)
    return loggers
