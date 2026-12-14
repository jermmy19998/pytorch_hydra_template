import logging
import warnings
from collections.abc import Sequence
from pathlib import Path

import rich
import rich.syntax
import rich.tree
from hydra.core.hydra_config import HydraConfig
from more_itertools import first_true
from omegaconf import DictConfig, OmegaConf, open_dict
from rich.console import Console
from rich.prompt import Prompt
from rich.text import Text

from source.utils.logging import RankedLogger, rank_zero_only

log = RankedLogger(__name__, rank_zero_only=True)


def job_log_handler():
    """Find the Hydra job log, not third-party or test capture handlers."""
    return first_true(
        logging.getLogger().handlers,
        pred=lambda h: isinstance(h, logging.FileHandler) and h.name == "file",
    )


def print_report(content, *, console=None, soft_wrap=False):
    """Mirror permanent Rich output to the job log without terminal control codes."""
    console = console or rich.get_console()
    console.print(content, soft_wrap=soft_wrap)
    handler = job_log_handler()
    if handler is None:
        return
    handler.acquire()
    try:
        plain = Console(
            file=handler.stream, width=console.width, force_terminal=False, color_system=None
        )
        plain.print(content, soft_wrap=soft_wrap)
    finally:
        handler.release()


@rank_zero_only
def print_config_tree(
    cfg: DictConfig,
    print_order: Sequence[str] = (
        "data",
        "model",
        "callbacks",
        "logger",
        "trainer",
        "paths",
        "extras",
    ),
    resolve: bool = False,
    save_to_file: bool = False,
) -> None:
    """Display priority fields first, then the remaining Hydra configuration."""
    tree = rich.tree.Tree(
        Text("CONFIG", style="bold bright_yellow"), style="bright_white", guide_style="bright_cyan"
    )

    queue = []
    for field in print_order:
        if field in cfg:
            queue.append(field)
        else:
            log.warning(
                f"Field '{field}' not found in config. Skipping '{field}' config printing..."
            )
    queue.extend(field for field in cfg if field not in print_order)
    for field in queue:
        branch = tree.add(Text(field, style="bold bright_cyan"))

        config_group = cfg[field]
        if isinstance(config_group, DictConfig):
            branch_content = OmegaConf.to_yaml(config_group, resolve=resolve)
        else:
            branch_content = str(config_group)

        branch.add(
            rich.syntax.Syntax(
                branch_content, "yaml", theme="ansi_dark", background_color="default"
            )
        )

    print_report(tree)

    if save_to_file:
        with open(Path(cfg.paths.output_dir, "config_tree.log"), "w") as file:
            rich.print(tree, file=file)


@rank_zero_only
def enforce_tags(cfg: DictConfig, save_to_file: bool = False) -> None:
    """Prompt for missing tags outside multirun mode."""
    if not cfg.get("tags"):
        if "id" in HydraConfig().cfg.hydra.job:
            raise ValueError("Specify tags before launching a multirun!")

        log.warning("No tags provided in config. Prompting user to input tags...")
        tags = Prompt.ask("Enter a list of comma separated tags", default="dev")
        tags = [t.strip() for t in tags.split(",") if t != ""]

        with open_dict(cfg):
            cfg.tags = tags

        log.info(f"Tags: {cfg.tags}")

    if save_to_file:
        with open(Path(cfg.paths.output_dir, "tags.log"), "w") as file:
            rich.print(cfg.tags, file=file)


def extras(cfg):
    options = cfg.get("extras") or {}
    if options.get("ignore_warnings"):
        warnings.filterwarnings("ignore")
    if options.get("enforce_tags"):
        enforce_tags(cfg, save_to_file=True)
    if options.get("print_config"):
        print_config_tree(cfg, resolve=True, save_to_file=True)
