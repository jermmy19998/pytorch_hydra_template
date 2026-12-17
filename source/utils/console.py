import logging
from collections.abc import Sequence
from pathlib import Path

import rich
import rich.syntax
import rich.tree
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.text import Text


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


def print_config_tree(
    config: DictConfig,
    print_order: Sequence[str] = (
        "data",
        "model",
        "callbacks",
        "logger",
        "trainer",
        "paths",
    ),
    resolve: bool = False,
    save_to_file: bool = False,
) -> None:
    """Display priority fields first, then the remaining Hydra configuration."""
    tree = rich.tree.Tree(
        Text("CONFIG", style="bold bright_yellow"), style="bright_white", guide_style="bright_cyan"
    )

    queue = [field for field in print_order if field in config]
    queue.extend(field for field in config if field != "hydra" and field not in print_order)
    for field in queue:
        branch = tree.add(Text(field, style="bold bright_cyan"))

        config_group = config[field]
        if isinstance(config_group, DictConfig):
            branch_content = OmegaConf.to_yaml(config_group, resolve=resolve)
        else:
            branch_content = str(config_group)

        branch.add(
            rich.syntax.Syntax(
                branch_content, "yaml", theme="ansi_dark", background_color="default"
            )
        )

    console = rich.get_console()
    console.print(tree)
    handler = job_log_handler()
    if handler:
        handler.acquire()
        try:
            Console(file=handler.stream, width=console.width, color_system=None).print(tree)
        finally:
            handler.release()

    if save_to_file:
        with open(Path(config.paths.output_dir, "config_tree.log"), "w") as file:
            rich.print(tree, file=file)
