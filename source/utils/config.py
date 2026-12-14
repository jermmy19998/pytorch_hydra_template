import warnings
from collections.abc import Callable
from functools import wraps
from itertools import islice
from typing import Any

from omegaconf import DictConfig, OmegaConf

from source.utils import console
from source.utils.logging import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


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


def extras(cfg: DictConfig) -> None:
    """Apply optional warning, tag and console settings."""
    if not cfg.get("extras"):
        log.warning("Extras config not found! <cfg.extras=null>")
        return

    if cfg.extras.get("ignore_warnings"):
        log.info("Disabling python warnings! <cfg.extras.ignore_warnings=True>")
        warnings.filterwarnings("ignore")

    if cfg.extras.get("enforce_tags"):
        log.info("Enforcing tags! <cfg.extras.enforce_tags=True>")
        console.enforce_tags(cfg, save_to_file=True)

    if cfg.extras.get("print_config"):
        log.info("Printing config tree with Rich! <cfg.extras.print_config=True>")
        console.print_config_tree(cfg, resolve=True, save_to_file=True)


def task_wrapper(task_func: Callable) -> Callable:
    """Report failures without swallowing the original traceback."""

    @wraps(task_func)
    def wrap(cfg: DictConfig):
        try:
            return task_func(cfg=cfg)
        except Exception:
            log.exception("Task failed")
            raise
        finally:
            log.info("Output dir: %s", cfg.paths.output_dir)

    return wrap


def get_metric_value(metric_dict: dict[str, Any], metric_name: str | None) -> float | None:
    """Return the requested sweep objective, if configured."""
    if not metric_name:
        return None

    if metric_name not in metric_dict:
        raise KeyError(
            f"Metric value not found! <metric_name={metric_name}>\n"
            "Make sure metric name logged in the model is correct!\n"
            "Make sure `optimized_metric` name in `hparams_search` config is correct!"
        )

    metric_value = metric_dict[metric_name].item()
    log.info(f"Retrieved metric value! <{metric_name}={metric_value}>")

    return metric_value


def batch_count(loader, limit):
    if isinstance(limit, int) and limit > 0:
        return min(len(loader), limit)
    if isinstance(limit, float) and 0 < limit <= 1:
        return max(1, int(len(loader) * limit))
    raise ValueError("Expected a positive batch count or fraction in (0,1]")


def batch_limit(options, stage):
    return (
        int(options.get("fast_dev_run", False))
        or options.get("overfit_batches")
        or options.get(f"limit_{stage}_batches", 1.0)
    )


def batches(loader, count, progress, label):
    items = islice(loader, count)
    return progress.wrap(items, count, label) if progress else items
