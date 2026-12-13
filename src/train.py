import os
from pathlib import Path

import hydra
import rootutils
from omegaconf import DictConfig

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))
from src.engine.distributed import launch
from src.utils import extras, get_metric_value, task_wrapper


@task_wrapper
def train(cfg: DictConfig):
    return launch(cfg)


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    extras(cfg)
    metrics, _ = train(cfg)
    return get_metric_value(metrics, cfg.get("optimized_metric"))


if __name__ == "__main__":
    main()
