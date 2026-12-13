<h1 align="center">PyTorch Hydra Template · v0.4.0</h1>

<div align="center">

**English** | [简体中文](README.zh-CN.md)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Hydra](https://img.shields.io/badge/Config-Hydra_1.3-89B8CD)](https://hydra.cc/)
[![DDP](https://img.shields.io/badge/DDP-torchrun-EE4C2C)](source/engine/distributed.py)
[![SwanLab](https://img.shields.io/badge/Tracking-SwanLab-635BFF)](configs/logger/swanlab.yaml)
<br>
[![Ruff](https://img.shields.io/badge/Code_style-Ruff-261230?logo=ruff)](https://docs.astral.sh/ruff/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit)](.pre-commit-config.yaml)
[![Tests](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/test.yml)
[![Code quality](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/code-quality-main.yaml/badge.svg?branch=main)](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/code-quality-main.yaml)
[![Coverage](https://codecov.io/gh/jermmy19998/pytorch_hydra_template/branch/main/graph/badge.svg)](https://codecov.io/gh/jermmy19998/pytorch_hydra_template)
<br>
[![MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/jermmy19998/pytorch_hydra_template/pulls)
[![Contributors](https://img.shields.io/github/contributors/jermmy19998/pytorch_hydra_template)](https://github.com/jermmy19998/pytorch_hydra_template/graphs/contributors)

</div>

A native PyTorch + Hydra template for single-device training, distributed training and cross-validation. 🚀

> **Attribution:** This project is adapted from [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) and retains the upstream [MIT license and copyright notice](LICENSE). This native PyTorch version is maintained independently. Its releases are not upstream releases.

## What changed from upstream

The template keeps the Hydra configuration groups, training and inference entry points, and MNIST example. A [native PyTorch engine](source/engine) replaces Lightning’s training loop. To change backpropagation, metric aggregation, or checkpoint selection, start with [engine.py](source/engine/engine.py) and [callbacks.py](source/engine/callbacks.py).

Hydra combines YAML configurations and creates objects. The engine handles training, validation, logging, distributed communication, and checkpoint recovery. It does not require Lightning, Fabric, TorchMetrics, or lightning-utilities.

## Getting started

```bash
git clone https://github.com/jermmy19998/pytorch_hydra_template.git
cd pytorch_hydra_template
```

All examples use Bash on Linux. Run them from the repository root with Python 3.11 or 3.12. If your environment is already set up, activate it and run the training commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python source/train.py debug=fdr
python source/train.py trainer.max_epochs=1 logger=csv seed=0
```

Alternatively, create a Conda environment with `conda env create -f environment.yaml`. Dependencies and CLI entry points are defined in `pyproject.toml`. Install again after moving the package. The commands `train_command` and `inference_command` work outside the checkout and correspond to `source/train.py` and `source/Inference.py`. From the repository root, you can also use `python -m source.train` and `python -m source.Inference` (capital `I` on case-sensitive systems).

The first run downloads MNIST into `data/`. The default configuration trains on CPU for 10 epochs with a batch size of 128 and an initial Adam learning rate of 0.001. To match earlier experiments, the data module combines all 70,000 examples and uses seed 42 to split them into 55,000 training, 5,000 validation, and 10,000 test examples. **This is not the official MNIST test split.** Do not compare scores directly with results on the official test set.

## Command-line help

Both entry points accept `-h` and `--help`. Help lists examples, available configuration groups, and the current configuration without starting training or downloading data. After installation, `train_command --help` and `inference_command --help` work too.

```bash
python source/train.py --help
python source/Inference.py --help
python source/train.py --cfg job trainer=ddp logger=swanlab
python source/train.py --hydra-help
torchrun --help
```

Use `--cfg job` to preview the composed configuration before training, `--hydra-help` for Hydra flags, and `torchrun --help` for process launch options.

## Tracking experiments with SwanLab

Install the optional dependency from the repository root. The [default offline configuration](configs/logger/swanlab.yaml) requires no login and does not upload the run:

```bash
python -m pip install -e ".[swanlab]"
python source/train.py logger=swanlab logger.swanlab.project=mnist logger.swanlab.name=baseline trainer.max_epochs=1
```

The run's `swanlog/` directory stores hyperparameters and metrics, by default under `logs/train/runs/<timestamp>/swanlog/`. Only global rank 0 creates a run under DDP. `debug=fdr` disables logging, so use the one-epoch command above to check SwanLab. To upload a new run, log in and explicitly select online mode:

```bash
swanlab login
python source/train.py logger=swanlab logger.swanlab.mode=online
```

## Calling the epoch functions directly

Run one CPU epoch on separate synthetic training and validation batches using [engine.py](source/engine/engine.py). No Hydra configuration or dataset download is needed.

```bash
python - <<'PY'
import torch
from source.engine import train_one_epoch, valid_one_epoch

torch.manual_seed(42)
device = torch.device("cpu")
model = torch.nn.Linear(8, 3).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()
train_loader = [(torch.randn(16, 8), torch.randint(3, (16,)))]
val_loader = [(torch.randn(8, 8), torch.randint(3, (8,)))]
print(train_one_epoch(model, train_loader, criterion, optimizer, device))
print(valid_one_epoch(model, val_loader, criterion, device))
PY
```

By default, both functions return `{"loss": ..., "acc": ...}`. `valid_one_epoch` leaves weights unchanged and also handles the test split. These classification loops expect `(images, targets)` batches and a criterion that returns the mean batch loss.

In [train.py](source/train.py), `main()` handles CLI startup and `train(cfg)` runs the epoch loop, validation and early stopping. `with_folds` in [oof.py](source/utils/oof.py) schedules selected folds and aggregates results. All folds in a DDP trial share one process group, but each gets a fresh model and optimizer. The same entry point applies batch limits, precision and timing for both validation and testing. The two epoch functions in [engine.py](source/engine/engine.py) share `_forward_batch` for device transfers, the forward pass, loss and metrics. Only `train_one_epoch` updates the model.

[builders.py](source/utils/builders.py) sets up the model, data and DDP; [precision.py](source/utils/precision.py) selects the AMP dtype. Batch limits and progress live in [utils.py](source/utils/utils.py), distributed metrics in [metrics.py](source/engine/metrics.py), and save/resume logic in [checkpoint.py](source/engine/checkpoint.py).

`trainer` is a Hydra config group, not a Python object. CLI overrides such as `trainer=ddp` still work. After `metrics, objects = train(cfg)`, use `objects["folds"][fold]` for multi-fold results. For ordinary or single-fold training, read `objects["optimizer"]`, `objects["scheduler"]`, `objects["epoch"]` (zero-based) and `objects["global_step"]` directly.

## Common commands

Activate your environment first. In Hydra, use `+` to add a missing field and `++` to add or override a field.

```bash
python source/train.py experiment=example
python source/train.py debug=limit
python source/train.py debug=overfit
python source/train.py debug=profiler
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp_sim
python source/train.py trainer=gpu +trainer.precision=16-mixed
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp
python source/train.py -m optimizer.lr=0.001,0.003
python source/train.py -m hparams_search=mnist_optuna hydra.sweeper.n_trials=3
```

GPU training requires compatible CUDA builds of PyTorch and torchvision. `torchrun` launches the distributed workers. CPU jobs use Gloo, and CUDA jobs prefer NCCL. The global batch size must be divisible by the total process count. `debug=fdr` runs one batch per stage without saving checkpoints or experiment metrics. `debug=profiler` reports stage timings.

### Using torchrun in Linux

```bash
source .venv/bin/activate
# Check the configuration with one batch on two CPU processes
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp_sim debug=fdr
# Train on two GPUs and save logs
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp logger=csv hydra.run.dir=logs/ddp
# Evaluate on two GPUs
torchrun --standalone --nproc-per-node=2 source/train.py train=false test=true trainer=ddp ckpt_path=logs/ddp/checkpoints/last.ckpt
```

Both `trainer=ddp` and `trainer=ddp_sim` default to `devices: auto`. Set the process count per machine with `--nproc-per-node`. If `torchrun` is not on your path, substitute `python -m torch.distributed.run`. For a single process, run `python source/train.py`. Do not start multiple Hydra controllers for the same job.

`LOCAL_RANK` selects the GPU on each machine. `RANK` and `WORLD_SIZE` determine data sharding and global metric aggregation. Only global rank 0 runs Hydra and writes logs and checkpoints. Other workers receive the same resolved configuration. Each trial in a sequential `-m` sweep creates and destroys its own process group. Multi-node runs require consistent code, data, and checkpoint paths across nodes. Only two CPU processes on one machine have been tested so far.

## Stratified K-fold cross-validation

`data.fold=null` keeps the original split. Set a zero-based fold index to use [stratified folds](source/dataset/components/folds.py) instead of `train_val_test_split`. Five folds give 48,000 training and 12,000 validation examples per job. The official 10,000 test examples stay separate. Keep `data.fold_seed=42` fixed across folds; `seed` controls training randomness.

```bash
# Single fold on one GPU
python source/train.py fold=2 trainer=gpu test=false seed=42

# Selected folds, sequential by default
python source/train.py fold=0,3 test=false seed=42

# One independent fold per visible GPU
python source/train.py fold=0,3 parallel=true test=false seed=42

# All folds on two GPUs, with remaining folds queued
CUDA_VISIBLE_DEVICES=0,1 python source/train.py fold=all parallel=true test=false seed=42 logger=csv hydra.run.dir=logs/cv

# Two GPUs working together on each fold (DDP)
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp fold=all test=false seed=42

# Evaluate one fold
python source/train.py train=false test=true fold=0 ckpt_path=logs/cv/fold_0/checkpoints/last.ckpt
```

`fold=0,3` is shorthand for `'data.folds=[0,3]'`. No quotes, brackets or `-m` are needed. `fold=all` uses `data.num_folds` (default: 5). Folds run sequentially by default, on CPU unless you select `trainer=gpu`.

`parallel=true` uses visible CUDA GPUs automatically. Each GPU trains one independent fold at a time and picks up another when free. With one GPU the folds run sequentially. Each fold uses the full `data.batch_size` and has its own model, optimizer, logs and checkpoints under `fold_<id>/`. Do not combine this mode with `torchrun` or `trainer=ddp`: DDP trains the same fold across all GPUs.

Legacy `data.fold=2` writes directly to the run directory. Do not combine it with `fold` or `data.folds`. Resume one fold at a time with matching split settings. Use `test=false` to avoid evaluating the test set after each fold.

[OOF](source/utils/oof.py) runs the selected checkpoint (final weights if none was saved) on the entire held-out fold on rank zero, except in `fast_dev_run`. The combined `oof.csv` contains original training IDs, folds, targets, predictions and class probabilities. `cv_results.csv` lists fold accuracies and checkpoint paths. `cv_summary.json` reports mean and population standard deviation across folds, pooled sample accuracy and coverage. Partial runs have `complete: false`. Use a new output directory for each experiment.

## Adapting to a new task

The model handles the forward pass only. Replace `source/dataset/`, `source/models/` and their Hydra configs, then change only the files relevant to your task:

| File | Responsibility | Configuration |
|---|---|---|
| [optimizer.py](source/engine/optimizer.py) | Trainable parameters, parameter groups and optimizer | `configs/optimizer/` |
| [scheduler.py](source/engine/scheduler.py) | Learning-rate policy and stepping | `configs/scheduler/` |
| [loss.py](source/engine/loss.py) | Build the loss on the target device | `configs/loss/` |
| [metrics.py](source/engine/metrics.py) | Accumulate metrics from model outputs and targets, optionally across ranks | `configs/metric/` |
| [engine.py](source/engine/engine.py) | Batch handling, training, validation and prediction conversion | `configs/trainer/` |

`metric=accuracy` maximizes `val/acc` by default. `metric=loss` minimizes `val/loss`. Best scores, default early stopping, checkpoint selection and CV summaries follow `metric.monitor` and `metric.mode`. CSV columns expand automatically. `scheduler=plateau` independently tracks `scheduler.monitor` (default `val/loss`). Use `~scheduler` to disable scheduling.

```bash
python source/train.py optimizer=adamw optimizer.lr=0.0003 scheduler=cosine metric=loss loss.label_smoothing=0.1
python source/train.py fold=0,3 test=false metric=loss logger=csv seed=42
```

On rank zero, OOF loads the selected weights and calls `valid_one_epoch(..., return_predictions=True, sync_dist=False)` directly to get scores, predictions and targets. It processes the full unsharded fold regardless of validation batch limits. `fast_dev_run` skips OOF. Normal validation and testing return scores only. Custom meters implement `update(loss, logits, targets)` and `compute(sync_dist=True)`; do not run collectives when `sync_dist=False`. `cv/mean` averages fold scores, not pooled nonlinear metrics such as AUC.

`predict_one_epoch` and OOF share `predictions_from_logits`. The example still assumes single-label classification for splitting and probability export. For regression or segmentation, adapt splitting, inference inputs and export formats as needed.

## Single-model and ensemble inference

[Inference.py](source/Inference.py) runs in one process. Select **one** of `cv_dir`, `ckpt_path`, or `ckpt_paths`. With `cv_dir`, it reads saved checkpoints from `cv_results.csv`, not a glob of every checkpoint. Use matching model settings. It averages softmax probabilities before choosing a class.

```bash
# All recorded folds
python source/Inference.py cv_dir=logs/cv output_file=logs/cv/predictions.csv

# One or several folds
python source/Inference.py cv_dir=logs/cv 'folds=[0]' input_dir=images
python source/Inference.py cv_dir=logs/cv 'folds=[0,2]' input_dir=images

# Explicit checkpoints
python source/Inference.py ckpt_path=logs/cv/fold_0/checkpoints/last.ckpt
python source/Inference.py 'ckpt_paths=[logs/cv/fold_0/checkpoints/last.ckpt,logs/cv/fold_2/checkpoints/last.ckpt]' input_dir=images
```

Without `input_dir`, inference uses official MNIST test images. A directory is scanned recursively; each image is converted to 28×28 grayscale and normalized like MNIST. `predictions.csv` contains the relative filename or test index, predicted class and probabilities.

## Checkpoints, resuming, and testing

`train=false test=true` requires `ckpt_path` and computes test metrics without building an optimizer. Use `Inference.py` to export class probabilities.

By default, training outputs go to `logs/train/runs/<timestamp>/`. Under `checkpoints/`, `last.ckpt` stores the latest epoch and `epoch_*.ckpt` stores the best epoch by `val/acc`. After training, the engine tests the best weights, or the current weights if checkpointing is disabled.

```bash
python source/train.py trainer.max_epochs=1 hydra.run.dir=logs/example
python source/train.py train=false test=true ckpt_path=logs/example/checkpoints/last.ckpt
python source/train.py ckpt_path=logs/example/checkpoints/last.ckpt trainer.max_epochs=3
```

`max_epochs` sets the target total, not the number of additional epochs. Use the same network configuration for evaluation and resuming. A full native checkpoint includes the model, optimizer, scheduler, gradient scaler, epoch, global step, early stopping state, best scores, data module state, and main process random states. Training resumes at epoch boundaries only.

Older checkpoints may work for evaluation if `weights_only=True` can load them and the `state_dict` keys match. Resuming directly from a full legacy framework snapshot is not guaranteed. Never disable safe loading for untrusted files.

`logger=csv` writes `csv/metrics.csv` and `csv/hparams.yaml` under the output directory. Install `tensorboard` to use `logger=tensorboard`. W&B, MLflow, Aim, Comet, and legacy Neptune adapters load their SDKs on demand. They require the corresponding packages and services. SDKs read credentials from the environment. The template does not contact these services unless you select a remote logger.

## Where to find each feature

| Upstream feature | Local implementation |
| --- | --- |
| `train` / `train=false test=true`, device placement, optimization, precision, gradient clipping | [train.py](source/train.py) and the epoch functions in [engine.py](source/engine/engine.py) |
| `LightningModule`, training, validation, test steps, optimizers | `MNISTModule(nn.Module)` in [model.py](source/models/model.py). The forward pass returns logits; the epoch functions compute loss and accuracy. |
| `LightningDataModule`, `save_hyperparameters` | [mnist_datamodule.py](source/dataset/mnist_datamodule.py) uses a plain Python class with explicit parameters, `prepare_data/setup/teardown`, and three data loaders. |
| `self.log`, `MeanMetric`, `Accuracy`, `MaxMetric` | `ClassificationMetrics` sums sample-weighted totals across processes before division and exposes `metrics` and `val/acc_best`. |
| `ModelCheckpoint`, `EarlyStopping`, Rich summaries and progress | [callbacks.py](source/engine/callbacks.py) counts validation checks for early stopping and uses end-of-epoch metrics for top-k checkpoints. |
| Logging and hyperparameters | [loggers.py](source/engine/loggers.py) and [logging_utils.py](source/utils/logging_utils.py). The entry points close loggers via `ExitStack`. |
| `seed_everything`, DDP, rank-zero logging | [seed.py](source/utils/seed.py), [distributed.py](source/engine/distributed.py) and [pylogger.py](source/utils/pylogger.py) |

The [network component](source/models/components/simple_dense_net.py) defines the layers. [model.py](source/models/model.py) defines only the model architecture. The [data component](source/dataset/components/transforms.py) handles image preprocessing, while the data module downloads, splits, and loads the dataset.

This template implements the features used by the example, not a full compatibility layer. For a new task, update `source/dataset` and `source/models`, then adjust `configs/data` and `configs/model`. Each `_target_` points to an importable local class or PyTorch object.

## Verification

```bash
python -m pytest -q
python -m pytest -k "not slow"
ruff check .
ruff format --check .
```

Tests cover data splits, consistency between training and checkpoint-only testing, resumed versus uninterrupted training, early stopping, top-k checkpoints, logging, two-process CPU training, and Hydra/Optuna sweeps. GPU, TensorBoard, and W&B tests run when their requirements are available.

Migration references: [API index](https://lightning.ai/docs/pytorch/stable/optional-api/api), [Trainer](https://lightning.ai/docs/pytorch/stable/common/trainer.html), [Model](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html), [Data](https://lightning.ai/docs/pytorch/stable/data/datamodule.html), [Checkpointing](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.ModelCheckpoint.html), [Early stopping](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.EarlyStopping.html), [Logging](https://lightning.ai/docs/pytorch/stable/extensions/logging.html).

## Version history

- **v0.4.0**: Separate optimizer, scheduler, loss and metric configs. OOF uses `valid_one_epoch` directly. Use `fold=0,3` or `fold=all` with `parallel=true` for one fold per visible GPU. Move `model.optimizer`, `model.scheduler` and `model.compile` in custom YAML to `optimizer`, `scheduler` and `trainer.compile`.
- **v0.3.0**: Moved `src` to `source`, simplified training, and added single/multi-fold runs, OOF, ensemble inference and SwanLab. Replace the standalone evaluation command with `python source/train.py train=false test=true ckpt_path=...`.
- **v0.2.1**: Added upstream attribution, migration notes, clone commands, and Python package metadata. Retained the local engine and configuration from v0.2.0.
- **v0.2.0 (local development)**: Migrated training, evaluation, logging, callbacks, and single-node distributed execution to native PyTorch while retaining the Hydra entry points.
