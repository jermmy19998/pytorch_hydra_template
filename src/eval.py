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
from src.utils import extras, task_wrapper


@task_wrapper
def evaluate(cfg: DictConfig):
    if not cfg.get("ckpt_path"):
        raise ValueError("Evaluation requires ckpt_path")
    return launch(cfg)


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig):
    extras(cfg)
    evaluate(cfg)


if __name__ == "__main__":
    main()
