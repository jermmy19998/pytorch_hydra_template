"""Native Python SDK adapters. Optional packages are imported only when selected."""

import csv
import json
from pathlib import Path

import yaml


class CSVLogger:
    def __init__(self, save_dir, name="csv", prefix=""):
        self.folder = Path(save_dir) / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.file = (self.folder / "metrics.csv").open("w+", encoding="utf-8", newline="")
        self.fields = ["step", "epoch"]
        self.writer = csv.DictWriter(self.file, fieldnames=self.fields)
        self.writer.writeheader()

    def log_hyperparams(self, params):
        (self.folder / "hparams.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")

    def log_metrics(self, metrics, step):
        row = {
            "step": step,
            **{self.prefix + k if k != "epoch" else k: v for k, v in metrics.items()},
        }
        new_fields = [key for key in row if key not in self.fields]
        if new_fields:
            # Extend the header only when a new stage or metric first appears.
            self.file.seek(0)
            previous = list(csv.DictReader(self.file))
            self.file.seek(0)
            self.file.truncate()
            self.fields.extend(new_fields)
            self.writer.writeheader()
            self.writer.writerows(previous)
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


class TensorBoardLogger:
    def __init__(self, save_dir, prefix=""):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(save_dir)
        self.prefix = prefix

    def log_hyperparams(self, params):
        self.writer.add_text("hparams", yaml.safe_dump(params))

    def log_metrics(self, metrics, step):
        for k, v in metrics.items():
            self.writer.add_scalar(self.prefix + k, v, step)

    def close(self):
        self.writer.close()


class WandbLogger:
    def __init__(self, save_dir, offline=False, id=None, **kwargs):
        import wandb

        self.run = wandb.init(
            dir=save_dir,
            mode="offline" if offline else "online",
            id=id,
            resume="allow" if id else None,
            **kwargs,
        )

    def log_hyperparams(self, params):
        self.run.config.update(params)

    def log_metrics(self, metrics, step):
        self.run.log({"trainer/global_step": step, **metrics})

    def close(self):
        self.run.finish()


class AimLogger:
    def __init__(self, **kwargs):
        from aim import Run

        self.run = Run(**kwargs)

    def log_hyperparams(self, params):
        self.run["hparams"] = params

    def log_metrics(self, metrics, step):
        for k, v in metrics.items():
            if k != "epoch":
                self.run.track(v, name=k, step=step, epoch=metrics["epoch"])

    def close(self):
        self.run.close()


class MLFlowLogger:
    def __init__(self, tracking_uri, tags=None, experiment_name="default"):
        import mlflow

        self.mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        mlflow.start_run(tags=tags)

    def log_hyperparams(self, params):
        self.mlflow.log_params({k: json.dumps(v) for k, v in params.items()})

    def log_metrics(self, metrics, step):
        self.mlflow.log_metrics(metrics, step=step)

    def close(self):
        self.mlflow.end_run()


class CometLogger:
    def __init__(self, project_name, offline=False, **kwargs):
        import comet_ml

        self.run = comet_ml.start(project_name=project_name, online=not offline, **kwargs)

    def log_hyperparams(self, params):
        self.run.log_parameters(params)

    def log_metrics(self, metrics, step):
        self.run.log_metrics(metrics, step=step)

    def close(self):
        self.run.end()


class NeptuneLogger:
    def __init__(self, project):
        import neptune

        self.run = neptune.init_run(project=project)

    def log_hyperparams(self, params):
        self.run["hparams"] = json.dumps(params)

    def log_metrics(self, metrics, step):
        for k, v in metrics.items():
            if k != "epoch":
                self.run[k].append(v, step=step)

    def close(self):
        self.run.stop()


class SwanLabLogger:
    """One run per Hydra job. Start only after hyperparameters are available."""

    def __init__(self, project, log_dir, mode="offline", **options):
        try:
            import swanlab
        except ImportError as exc:
            raise ImportError(
                'Install SwanLab with: python -m pip install -e ".[swanlab]"'
            ) from exc
        self.sdk = swanlab
        self.options = dict(options, project=project, log_dir=log_dir, mode=mode)
        self.run = None
        self.last_epoch_step = None

    def log_hyperparams(self, params):
        options = self.options.copy()
        if not options.get("name"):
            options["name"] = params.get("run_name")
        self.run = self.sdk.init(config=params, **options)

    def log_metrics(self, metrics, step):
        # Train, validation and test can share a global step; log epoch only once.
        values = dict(metrics)
        if self.last_epoch_step == step:
            values.pop("epoch", None)
        self.run.log(values, step=step)
        self.last_epoch_step = step

    def close(self):
        if self.run is not None:
            self.run.finish()
            self.run = None
