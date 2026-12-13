import warnings
from collections.abc import Callable
from functools import wraps
from itertools import islice
from typing import Any

from omegaconf import DictConfig

from source.utils import pylogger, rich_utils

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def extras(cfg: DictConfig) -> None:
    """Applies optional utilities before the task is started.

    Utilities:
        - Ignoring python warnings
        - Setting tags from command line
        - Rich config printing

    :param cfg: A DictConfig object containing the config tree.
    """
    # return if no `extras` config
    if not cfg.get("extras"):
        log.warning("Extras config not found! <cfg.extras=null>")
        return

    # disable python warnings
    if cfg.extras.get("ignore_warnings"):
        log.info("Disabling python warnings! <cfg.extras.ignore_warnings=True>")
        warnings.filterwarnings("ignore")

    # prompt user to input tags from command line if none are provided in the config
    if cfg.extras.get("enforce_tags"):
        log.info("Enforcing tags! <cfg.extras.enforce_tags=True>")
        rich_utils.enforce_tags(cfg, save_to_file=True)

    # pretty print config tree using Rich library
    if cfg.extras.get("print_config"):
        log.info("Printing config tree with Rich! <cfg.extras.print_config=True>")
        rich_utils.print_config_tree(cfg, resolve=True, save_to_file=True)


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
    """Safely retrieves value of the metric logged in the model.

    :param metric_dict: A dict containing metric values.
    :param metric_name: If provided, the name of the metric to retrieve.
    :return: If a metric name was provided, the value of the metric.
    """
    if not metric_name:
        log.info("Metric name is None! Skipping metric value retrieval...")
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
