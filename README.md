<h1 align="center">PyTorch Hydra Template · v0.8.1</h1>

<div align="center">

**English** | [简体中文](README.zh-CN.md)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Hydra](https://img.shields.io/badge/Config-Hydra_1.3-89B8CD)](https://hydra.cc/)
[![DDP](https://img.shields.io/badge/DDP-torchrun-EE4C2C)](source/engine/distributed.py)
[![Ruff](https://img.shields.io/badge/Code_style-Ruff-261230?logo=ruff)](https://docs.astral.sh/ruff/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit)](.pre-commit-config.yaml)
<br>

<a href="configs/base.yaml"><img src="docs/assets/wandb.svg" height="36" alt="Weights &amp; Biases"></a>&nbsp;&nbsp;
<a href="configs/base.yaml"><img src="docs/assets/swanlab.svg" height="36" alt="SwanLab"></a>&nbsp;&nbsp;
<a href="configs/base.yaml"><img src="docs/assets/fiftyone.png" height="36" alt="FiftyOne"></a>

[![Tests](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/test.yml)
[![Code quality](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/code-quality-main.yaml/badge.svg?branch=main)](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/code-quality-main.yaml)
[![Coverage](https://codecov.io/gh/jermmy19998/pytorch_hydra_template/branch/main/graph/badge.svg)](https://codecov.io/gh/jermmy19998/pytorch_hydra_template)
[![MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/jermmy19998/pytorch_hydra_template/pulls)
[![Contributors](https://img.shields.io/github/contributors/jermmy19998/pytorch_hydra_template)](https://github.com/jermmy19998/pytorch_hydra_template/graphs/contributors)

</div>

Train **classification, regression, 2D semantic segmentation and object detection** with one native PyTorch training loop. Run on a single device, distribute a fold with `torchrun` or train independent folds in parallel.

[Start with MNIST](#getting-started) · [Choose a task](#task-and-experiment-settings) · [Prepare a fold CSV](#csv-folds-and-volume-review)

Use [train.yaml](configs/train.yaml) for daily experiments and [base.yaml](configs/base.yaml) for shared presets. Bring an existing split or generate it once. Training, out-of-fold (OOF) validation and review reuse the same sample IDs.

> **Attribution:** This project is adapted from [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) and retains the upstream [MIT license and copyright notice](LICENSE). This native PyTorch version is maintained independently. Its releases are not upstream releases.

## What changed from upstream

The template keeps the Hydra configuration groups, training and inference entry points, and MNIST example. A [native PyTorch engine](source/engine) replaces Lightning’s training loop. To change backpropagation, metric aggregation, or checkpoint selection, start with [engine.py](source/engine/engine.py) and [callbacks.py](source/engine/callbacks.py).

Hydra combines YAML configurations and creates objects. The engine handles training, validation, logging, distributed communication, and checkpoint recovery. It does not require Lightning, Fabric, TorchMetrics, or lightning-utilities.

## Getting started

```bash
git clone https://github.com/jermmy19998/pytorch_hydra_template.git
cd pytorch_hydra_template
```

Run the following commands from the repository root in Linux Bash. Choose **one** environment. Both options install the project and the `dev` and `search` extras from `pyproject.toml`.

For SwanLab tracking and the FiftyOne viewer, run the last command in your chosen block. Skip it for CSV training and offline error reports (`launch=false`).

### uv

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -e '.[dev,search]'
# Optional: experiment tracking and visual error analysis
uv pip install -e ".[swanlab,fiftyone]"
```

### Conda

```bash
conda env create -f environment.yaml
conda activate torch-hydra
# Optional: experiment tracking and visual error analysis
python -m pip install -e ".[swanlab,fiftyone]"
```

### Verify the installation

```bash
python -m pip check
python source/train.py --help
test -f data/fold.csv || python source/gen_fold.py
python source/train.py debug=fdr fold=1
python source/train.py fold=1 trainer.max_epochs=1 logger=csv seed=0
```

Dependencies and CLI entry points are defined in `pyproject.toml`. Reinstall the editable package after moving the checkout. The installed commands `train_command`, `inference_command` and `analyze_command` also work outside the repository.

The examples assume a fresh MNIST workspace. Skip generation if you already have a CSV and use your own fold IDs. Training requires `data/fold.csv` or `data.fold_csv=PATH`; it never creates splits or evaluates a test set. The generator downloads MNIST if needed. For NIfTI, install `python -m pip install -e ".[volumes]"`.

## Task and experiment settings

Edit [train.yaml](configs/train.yaml) for daily settings: task (in `defaults`), folds, learning rate, epochs, batch size, workers, class count and transforms. [base.yaml](configs/base.yaml) holds the less frequently changed Hydra presets and CLI help. Existing overrides such as `optimizer.lr` still work and take precedence over `lr`. For programmatic Hydra composition, import `source.config` first.

All tasks share `train_one_epoch` and `valid_one_epoch`. [Task adapters](source/engine/tasks.py) prepare batches and interpret model outputs. The two spatial presets use RGB images and torchvision models initialized without downloads. Set `num_classes` **including background 0** (default 2). Training flips are paired with masks or boxes; validation, OOF and inference never flip. Use `transforms.rgb_mean` and `transforms.rgb_std` together for segmentation. Detection normalizes internally.

- **2D semantic segmentation** (`task=segmentation`): LR-ASPP, 128×128 by default. Use aligned single-channel masks containing class IDs, not scaled colors. Dice and IoU are foreground macro scores on the resized grid. OOF writes discrete PNG masks at the original resolution for separate review.
- **2D object detection** (`task=detection`): Faster R-CNN, resize limit 320. Supply JSON arrays of original pixel `[x1,y1,x2,y2]` boxes and integer labels starting at 1. Empty arrays denote negatives. Each validation fold needs an annotated object. Validation uses COCO mAP and AP50, not loss. Use EMA rather than SWA. OOF includes predicted boxes, labels and scores.

Example `data/seg.csv` and `data/det.csv` (paths relative to each CSV):

```csv
sample_id,filepath,fold,mask_path
a,images/a.png,1,masks/a.png
b,images/b.png,2,masks/b.png
```

```csv
sample_id,filepath,fold,boxes,labels
a,images/a.png,1,"[[2,3,40,50]]",[1]
b,images/b.png,2,"[[3,5,32,34]]",[1]
c,images/c.png,2,[],[]
```

```bash
python source/train.py task=classification fold=1 epochs=3 lr=0.0003 batch_size=64 workers=2
python source/train.py task=segmentation data.fold_csv=data/seg.csv fold=all epochs=5 transforms.horizontal_flip=0.5 hydra.run.dir=logs/seg
python source/train.py task=detection data.fold_csv=data/det.csv fold=all epochs=5 batch_size=2 hydra.run.dir=logs/det
python source/inference.py task=segmentation cv_dir=logs/seg input_csv=data/unseen.csv
python source/inference.py task=detection cv_dir=logs/det input_csv=data/unseen.csv
python source/analyze.py mode=segmentation manifest=logs/seg/oof.csv launch=false
```

For unseen images `sample_id,filepath` is enough. Match training `task` and `num_classes`. Multi-fold inference averages segmentation probabilities or applies class-wise NMS to detections (IoU 0.5, up to 100 per image).

## Training options

`task=classification` is the default. `task=regression` predicts a single number with MSE and MAE by default. The example treats the digit as a numeric target. Replace the data in [dataset.py](source/dataset/dataset.py); [loader.py](source/dataset/loader.py) handles loaders and samplers. Both tasks read the same CSV contract. For continuous regression targets, generate folds with `strategy=kfold` or `strategy=group`.

Both schedules use timm. Plateau steps by epoch; cosine can also step per optimizer update. An accumulation window averages samples, including a shorter final window. EMA updates after each successful optimizer step; SWA averages epochs and recalibrates BatchNorm on training data. Choose one. Validation, best weights, OOF and inference use the same selected weights. Full checkpoints also store the raw model and averaging state. `trainer.check_finite=true` checks losses, gradients and metrics. `strict_resume=true` checks the recorded configuration, data fingerprint and world size; keep cosine `scheduler.T_max` fixed when resuming.

```bash
# Warm up for two epochs, then decay per optimizer update
python source/train.py scheduler=cosine scheduler.warmup_epochs=2 scheduler.interval=step trainer.accumulate_grad_batches=4 ema=true

# SWA instead of EMA
python source/train.py swa=true swa_start=6

# Scalar regression on MNIST digit values
python source/train.py task=regression fold=all metric=rmse logger=csv hydra.run.dir=logs/digit_regression
python source/inference.py task=regression cv_dir=logs/digit_regression

# Save every epoch, every fifth epoch, or only the latest three archives
python source/train.py callbacks.model_checkpoint.every_n_epochs=1
python source/train.py callbacks.model_checkpoint.every_n_epochs=5
python source/train.py callbacks.model_checkpoint.keep_last_n=3

# Best and last only, best only, or last only
python source/train.py callbacks.model_checkpoint.every_n_epochs=null
python source/train.py callbacks.model_checkpoint.every_n_epochs=null callbacks.model_checkpoint.save_last=false
python source/train.py callbacks.model_checkpoint.every_n_epochs=null callbacks.model_checkpoint.save_top_k=0
```

## Command-line help

`python source/train.py --help` lists the bundled training options, defaults and ranges. Use `--cfg job` for the configuration after overrides.

```bash
python source/train.py --help
python source/inference.py --help
python source/analyze.py --help
python source/train.py --cfg job trainer=ddp logger=swanlab
python source/train.py --hydra-help
torchrun --help
```

Use `--cfg job` to preview the composed configuration before training, `--hydra-help` for Hydra flags, and `torchrun --help` for process launch options.

### Training parameter reference

Expand a section to see the same options as `train.py --help`. Built-in trainer fields use `key=value` directly. After editing `configs/base.yaml`, run `python scripts/sync_help.py` to refresh both references.

<details>
<summary>Presets</summary>

```text
  task                  classification (default) | regression | segmentation | detection
  data                  mnist (default)
  model                 mnist (default) | volume (3D) | lraspp | fasterrcnn
  trainer               default | cpu | gpu | mps | ddp (CUDA) | ddp_sim (CPU DDP)
  optimizer             adam (default) | adamw
  scheduler             plateau (default) | cosine; use '~scheduler' to disable
  loss                  cross_entropy (classification) | mse (regression default) | mae | detector
  metric                accuracy (classification) | loss | mae (regression default) | rmse
                        volume_acc | volume_auc (binary) | volume_loss | dice | map
  callbacks             default | none | model_checkpoint | early_stopping |
                        model_summary | rich_progress_bar
  logger                omitted (off) | csv | swanlab | wandb | tensorboard | aim |
                        comet | mlflow | neptune | many_loggers (csv+tensorboard+wandb)
                        logger=csv,swanlab combines loggers; -m sweeps them instead
  experiment            omitted | example (overrides several training defaults)
  debug                 omitted | default (1 epoch) | fdr (1 batch) | limit (subset) |
                        overfit (3 batches) | profiler (timings); disables callbacks/loggers
  hparams_search        omitted | mnist_optuna (requires the search extra)
  paths, extras, hydra  default; local=default is optional and machine-specific
```

</details>

<details>
<summary>Run and folds</summary>

```text
  lr, epochs, workers   positive learning rate (0.001), epoch count (10), workers >= 0 (0)
  batch_size            global batch size; defaults to preset.batch_size (128/8/2)
  num_classes           defaults to preset.classes; spatial tasks include background (2)
  transforms.mean, transforms.std          grayscale channel lists (MNIST) or both null
  transforms.rgb_mean, transforms.rgb_std  RGB lists or both null (default); detector normalizes internally
  transforms.horizontal_flip, transforms.vertical_flip  training probabilities [0,1] (0)
  data.transforms, data.num_classes        inherit transforms and num_classes
  model.num_classes, metric.meter.num_classes  inherit num_classes on spatial heads and Dice
  model.size            detector resize limit; inherits data.image_size
  loss._partial_        true for detector loss reduction
  plateau_monitor, plateau_mode  detector defaults val/map, max; others val/loss, min
  ema                   bool (false); average after every optimizer update
  ema_decay             number in [0,1) (0.999)
  swa                   bool (false); average at epoch end; mutually exclusive with ema
  swa_start             first SWA epoch (1, one-based)
  strict_resume         bool (true); check settings, world size and data fingerprint
  output_policy         error (default) | overwrite; use a fresh directory for resume
  ckpt_path             null (default) | checkpoint path; resume one split only
  seed                  integer (42) | null to skip global seeding
  tags                  string list ([]); e.g. 'tags=[baseline,aug]'
  task_name             string (train); controls the log filename
  run_id                string (generated from time, model, metric, seed, LR and batch size)
  fold                  all (default) | 1 | 1,3 | A,B; use IDs from the CSV
                        Run python source/gen_fold.py first if you have no CSV.
  aggregation           none (default) | mean | max | topk_mean | weighted_mean | vote
  top_k                 positive integer (5); topk_mean uses up to this many slices
  parallel              bool (false); one fold per visible GPU, no torchrun or DDP
  oof                   true (default) | false
                        Exports held-out predictions. Does not toggle epoch validation.
                        Fast dev runs skip OOF. No separate test switch.
```

</details>

<details>
<summary>Dataset and model</summary>

```text
  data.data_dir              directory (paths.data_dir)
  data.fold_csv              auto (data_dir/fold.csv) | CSV path (required)
  data.image_root            path for relative images (default: CSV directory)
  data.input_type            2d (default) | rgb | 2.5d | 3d
  data.image_size            28 (default) | positive integer | null (native) | [D,H,W] (3d); spatial >=64
  CSV column overrides       null (canonical name) or original header for each key:
                             data.columns.sample_id, data.columns.filepath, data.columns.fold,
                             data.columns.target, data.columns.group_id, data.columns.volume_id,
                             data.columns.slice_id, data.columns.volume_target, data.columns.weight,
                             data.columns.mask_path, data.columns.prediction_path,
                               data.columns.boxes, data.columns.labels
  data.batch_size            positive global integer (128), divisible by world size
  data.task                  inherits task; classification | regression | segmentation | detection
  data.seed                  integer | null (inherits seed); loader randomness
  data.num_workers           integer >= 0 (0)
  data.pin_memory            bool (false)
  model.net.input_size       positive integer (784 for MNIST)
  model.net.lin1_size        positive integer (64)
  model.net.lin2_size        positive integer (128)
  model.net.lin3_size        positive integer (64)
  model.net.output_size      positive integer (10 classes for MNIST)
```

</details>

<details>
<summary>Trainer</summary>

```text
  trainer.accelerator              cpu (default) | auto | gpu | cuda | mps
  trainer.devices                  1 (default) | auto | local torchrun process count
  trainer.min_epochs               integer >= 0 (1); early stopping lower bound
  trainer.max_epochs               positive integer (10)
  trainer.check_val_every_n_epoch  positive integer (1)
  trainer.default_root_dir         directory (paths.output_dir)
  trainer.compile                  bool (false)
  trainer.deterministic            bool (false); takes priority over benchmark
  trainer.benchmark                bool (false); cuDNN benchmarking
  trainer.strategy               auto (default) | ddp (requires torchrun)
  trainer.sync_batchnorm         bool (true in trainer=ddp, otherwise false); CUDA DDP
  trainer.precision              32 (default) | 32-true | 16 | 16-mixed | bf16 | bf16-mixed
                                   CPU maps FP16 to BF16
  trainer.accumulate_grad_batches  positive integer (1); align mid-epoch validation to updates
  trainer.check_finite             bool (true); check losses, gradients and scores
  trainer.gradient_clip_val      null (default) | positive maximum gradient norm
  trainer.val_check_interval     positive batch count | fraction in (0,1] (1.0)
  trainer.limit_train_batches    positive batch count | fraction in (0,1] (1.0)
  trainer.limit_val_batches      positive batch count | fraction in (0,1] (1.0)
  trainer.overfit_batches        0 (off) | positive count | fraction in (0,1]
  trainer.fast_dev_run           bool (false); true runs one batch per stage
  trainer.detect_anomaly         bool (false)
  trainer.profiler               null (off) | simple
```

</details>

<details>
<summary>Optimization and metrics</summary>

```text
  optimizer.lr              number >= 0 (0.001)
  optimizer.weight_decay    number >= 0 (adam: 0.0, adamw: 0.01)
  scheduler.interval        epoch (default) | step (cosine only, per optimizer update)
  scheduler.warmup_epochs   non-negative integer (0); less than T_max for cosine
  scheduler.warmup_lr       initial warmup LR (0.000001)
  scheduler.min_lr          minimum LR (0.0)
  scheduler.monitor         plateau: logged metric key (val/loss)
  scheduler.mode            plateau: min (default) | max
  scheduler.factor          plateau: multiplier in [0,1) (0.1)
  scheduler.patience        plateau: integer >= 0 (10)
  scheduler.T_max           cosine: positive integer (trainer.max_epochs)
  loss.label_smoothing      number in [0,1] (0.0)
  metric.monitor            val/acc | val/loss | val/mae | val/rmse | val/dice | val/map | custom val/<key>
                            val/volume_acc | val/volume_auc | val/volume_loss
  metric.mode               max (accuracy) | min (loss, mae, rmse)
  metric.meter.task         inherits task with metric=loss
  metric.meter._partial_    true (required for the device-aware meter factory)
  optimized_metric        logged scalar key (unset; Optuna uses the best monitored value)
```

</details>

<details>
<summary>Callbacks: defaults below use callbacks=default</summary>

```text
  callbacks.rich_progress_bar.live             bool (true); false keeps summaries only
  callbacks.model_summary.max_depth            -1 (all) | integer >= 0
  callbacks.model_checkpoint.dirpath           directory (output_dir/checkpoints) | null
  callbacks.model_checkpoint.filename          template (best) | null; best.ckpt + best.json track the winner
  callbacks.model_checkpoint.monitor           logged key (metric.monitor) | null
  callbacks.model_checkpoint.mode              min | max (metric.mode)
  callbacks.model_checkpoint.save_top_k        -1 (all) | 0 (none) | positive integer (1)
  callbacks.model_checkpoint.save_last         bool (true) | null (off)
  callbacks.model_checkpoint.save_weights_only bool (false); true prevents full resume
  callbacks.model_checkpoint.every_n_epochs    N >= 1 (1, every epoch) | null (off)
  callbacks.model_checkpoint.keep_last_n       null (unlimited) | N >= 1; keep N archives
  callbacks.model_checkpoint.auto_insert_metric_name  bool (false)
  callbacks.model_checkpoint.verbose           bool (false)
  callbacks.early_stopping.monitor             logged key (metric.monitor); required standalone
  callbacks.early_stopping.mode                min | max (metric.mode)
  callbacks.early_stopping.patience            integer >= 0 (100 validation checks)
  callbacks.early_stopping.min_delta           number (0.0)
  callbacks.early_stopping.strict              bool (true)
  callbacks.early_stopping.check_finite        bool (true)
  callbacks.early_stopping.stopping_threshold  null (off) | number
  callbacks.early_stopping.divergence_threshold  null (off) | number
  callbacks.early_stopping.check_on_train_epoch_end  null (auto) | true | false
  callbacks.early_stopping.verbose             bool (false)
```

</details>

<details>
<summary>Logger fields: select the matching logger first; external SDKs are optional</summary>

```text
  logger.csv.save_dir                  directory (paths.output_dir)
  logger.csv.name                      subdirectory (csv/)
  logger.csv.prefix                    string (empty)
  logger.swanlab.mode                  offline (default) | online | local | disabled
  logger.swanlab.project               string (torch-hydra-template)
  logger.swanlab.name                  string | null (auto)
  logger.swanlab.workspace             string | null (default)
  logger.swanlab.log_dir               directory (output_dir/swanlog)
  logger.swanlab.tags                  string list (tags)
  logger.swanlab.job_type              string (task_name)
  logger.wandb.save_dir                directory (paths.output_dir)
  logger.wandb.offline                 bool (false)
  logger.wandb.id                      string | null (new run)
  logger.wandb.project                 string (torch-hydra-template)
  logger.wandb.group                   string (empty)
  logger.wandb.tags                    string list ([])
  logger.wandb.job_type                string (empty)
  logger.tensorboard.save_dir          directory (output_dir/tensorboard)
  logger.tensorboard.prefix            string (empty)
  logger.aim.repo                      directory (paths.root_dir)
  logger.aim.experiment                string | null (default)
  logger.aim.system_tracking_interval  seconds (10)
  logger.aim.log_system_params         bool (true)
  logger.aim.capture_terminal_logs     bool (false)
  logger.comet.project_name            string (torch-hydra-template)
  logger.comet.offline                 bool (false)
  logger.mlflow.tracking_uri           URI (SQLite under paths.log_dir)
  logger.mlflow.tags                   mapping | null (default)
  logger.mlflow.experiment_name      string (default)
  logger.neptune.project               workspace/project string
```

</details>

<details>
<summary>Paths, display and custom components</summary>

```text
  paths.root_dir             project directory (PROJECT_ROOT)
  paths.data_dir             dataset directory (root_dir/data)
  paths.log_dir              experiment directory (root_dir/logs)
  paths.output_dir           runtime output directory; prefer hydra.run.dir
  paths.work_dir             working directory (Hydra runtime cwd)
  extras.ignore_warnings     bool (false)
  extras.enforce_tags        bool (false)
  extras.print_config        bool (true)
  model._target_, model.net._target_, optimizer._target_,
  scheduler._target_, loss._target_, metric.meter._target_, callbacks.<name>._target_,
  logger.<name>._target_     importable Python class or factory; extra keys depend on it
```

</details>

<details>
<summary>Hydra and sweeps</summary>

```text
  hydra.run.dir              output directory (logs/<run_id>)
  hydra.sweep.dir            sweep directory (logs/sweep_<timestamp>)
  hydra.sweep.subdir         trial directory template (job number and run ID)
  hydra.job_logging.root.level  DEBUG | INFO (default) | WARNING | ERROR | CRITICAL
  hydra.job_logging.handlers.file.filename  log path (output_dir/<task_name>.log)
  With hparams_search=mnist_optuna:
  hydra.sweeper.direction    minimize | maximize (from metric.mode)
  hydra.sweeper.n_trials     positive integer (20)
  hydra.sweeper.n_jobs       positive integer (1)
  hydra.sweeper.storage      storage URL | null (in memory)
  hydra.sweeper.study_name   string | null (auto)
  hydra.sweeper._target_     sweeper class (OptunaSweeper)
  hydra.sweeper.sampler._target_  sampler class (TPESampler)
  hydra.sweeper.sampler.seed  integer (1234)
  hydra.sweeper.sampler.n_startup_trials  integer >= 0 (10)
  hydra.sweeper.params       search expressions: optimizer.lr, data.batch_size,
                             model.net.lin1_size, model.net.lin2_size, model.net.lin3_size
```

</details>

<details>
<summary>Command flags</summary>

```text
  -h, --help                 this reference
  -c, --cfg job|hydra|all    show configuration without running; --resolve expands values
  -p, --package NAME         select a config subtree with --cfg
  -r, --run                  single run (default)
  -m, --multirun             sweep, e.g. -m optimizer.lr=0.001,0.003
  -cp, --config-path PATH    replace the config search path
  -cn, --config-name NAME    select a config (train)
  -cd, --config-dir PATH     add a config directory
  -i, --info                 all | config | defaults | defaults-tree | plugins | searchpath
  -sc, --shell-completion    install=bash | uninstall=bash | install=fish | uninstall=fish
  --experimental-rerun PATH  rerun a saved Hydra job
  --version                  Hydra version
  --hydra-help               Hydra flags and plugin-specific groups
```

</details>

## Finding and reproducing an experiment

The directory name includes the timestamp, model and metric **config names**, seed, learning rate and batch size. `logger=csv,swanlab` enables both loggers without quotes. With `-m`, commas still mean a Hydra sweep. SwanLab defaults to offline mode and uses the run name plus a fold suffix when applicable. A custom `logger.swanlab.name` only changes the display name.

```bash
python -m pip install -e ".[swanlab]"
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
python source/train.py trainer.max_epochs=1 logger=csv,swanlab seed=42 trainer.deterministic=true
```

Training defaults to `seed=42` (`seed=null` opts out). The generator has its own `seed` in `configs/base.yaml`; changing the training seed never reshuffles the CSV. `trainer.deterministic=true` enforces deterministic algorithms and disables cuDNN benchmarking; unsupported operations can fail. Set the environment before Python starts. Strict mode is optional and can slow training.

Use a fresh directory for each run. For each saved run or fold, `run.json` points to the best checkpoint, last checkpoint and `repro/<snapshot_id>.zip`. The native checkpoint's `run` metadata, CSV hyperparameters and SwanLab config share that snapshot ID. Non-debug training captures the working `source/**/*.py`, YAML configs (except `configs/local`), resolved settings, package versions, runtime details and file hashes. Snapshots read files directly from disk at training time, including local edits and new source files. They require neither Git nor GitHub. Treat archives as private: resolved configuration may contain sensitive values.

To replay, replace `YOUR_RUN_ID` and the fold directory. Use a trusted archive, the same environment and original data. Check `requirements.lock` and `manifest.json` when recreating an environment. The replay uses CSV only and a fresh output directory.

```bash
run=logs/YOUR_RUN_ID/fold_1
cat "$run/run.json"
archive=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_path"])' "$run/run.json")
work=$(mktemp -d)
python -m zipfile -e "$archive" "$work"
cd "$work"
cat manifest.json
python source/train.py --config-name replay
```

For DDP, use the original `torchrun` process count. When moving data, override `data.data_dir`; for a resumed run also preserve the input checkpoint and override `ckpt_path` if needed. Replay checks world size, the parent checkpoint hash and the MNIST data/split hash. Implement `fingerprint()` for custom datasets. The archive does not contain datasets, external code or weights. Back those up separately. A different device, software stack or unseeded run may not reproduce bit for bit. Older runs have no retroactive snapshot.

## Exporting weights and deployment models

Training writes `.ckpt` (full state by default). Only a full checkpoint supports resume. `.pt` and `.pth` export plain state dictionaries, `.torchscript` is a scripted module for legacy consumers, and `.onnx` is a dynamic-batch inference graph. The exporter checks ONNX outputs against PyTorch at batch sizes 1 and 2. It takes a single float input and returns raw logits; preprocessing is external. Only ONNX needs the optional extra.

```bash
python -m pip install -e ".[onnx]"
python source/export_onnx.py --help
ckpt=logs/YOUR_RUN_ID/fold_1/checkpoints/last.ckpt
python source/export_onnx.py "$ckpt" model.pt
python source/export_onnx.py "$ckpt" model.pth
python source/export_onnx.py "$ckpt" model.torchscript
python source/export_onnx.py "$ckpt" model.onnx --shape 1 28 28
```

Use `best_model_path` from `run.json` instead of `last.ckpt` for the best model. Default architecture: MNIST. For changed architectures, run the archived `source/export_onnx.py` with `--config resolved.yaml` from the extracted directory and an absolute checkpoint path. `--shape` excludes the batch dimension. Existing outputs are never intentionally overwritten. The installed shortcut is `export_command`.

## Tracking experiments with SwanLab

Install the optional dependency from the repository root. The [default offline configuration](configs/base.yaml) requires no login and does not upload the run:

```bash
python -m pip install -e ".[swanlab]"
python source/train.py logger=swanlab logger.swanlab.project=mnist logger.swanlab.name=baseline trainer.max_epochs=1
```

The run's `swanlog/` directory stores hyperparameters and metrics, by default under `logs/<run_id>/fold_<id>/swanlog/`. Only global rank 0 creates a run under DDP. `debug=fdr` disables logging, so use the one-epoch command above to check SwanLab. To upload a new run, log in and explicitly select online mode:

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

By default, both functions return `{"loss": ..., "acc": ...}`. `valid_one_epoch` leaves weights unchanged. These classification loops expect `(images, targets)` batches and a criterion that returns the mean batch loss.

[train.py](source/train.py) selects folds explicitly in `train(cfg)`. Each `train_split` creates a fresh model and calls `train_one_epoch` and `valid_one_epoch`. [oof.py](source/oof.py) reuses validation and merges predictions.

[dataset.py](source/dataset/dataset.py) selects native subsets. [loader.py](source/dataset/loader.py) builds the loaders. [factory.py](source/utils/factory.py) builds the model, callbacks and loggers.

`trainer` is a Hydra config group, not a Python object. CLI overrides such as `trainer=ddp` still work. After `metrics, objects = train(cfg)`, use `objects["folds"][fold]` for multi-fold results. For single-fold training, read `objects["optimizer"]`, `objects["scheduler"]`, `objects["epoch"]` (zero-based) and `objects["global_step"]` directly.

## Common commands

Activate your environment first. In Hydra, use `+` to add a missing field and `++` to add or override a field.

```bash
python source/train.py experiment=example
python source/train.py debug=limit
python source/train.py debug=overfit
python source/train.py debug=profiler
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp_sim
python source/train.py trainer=gpu trainer.precision=16-mixed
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
# Resume one fold on two GPUs
torchrun --standalone --nproc-per-node=2 source/train.py fold=1 trainer=ddp ckpt_path=logs/ddp/fold_1/checkpoints/last.ckpt trainer.max_epochs=20
```

Both `trainer=ddp` and `trainer=ddp_sim` default to `devices: auto`. Set the process count per machine with `--nproc-per-node`. If `torchrun` is not on your path, substitute `python -m torch.distributed.run`. For a single process, run `python source/train.py`. Do not start multiple Hydra controllers for the same job.

`LOCAL_RANK` selects the GPU on each machine. `RANK` and `WORLD_SIZE` determine data sharding and global metric aggregation. Only global rank 0 runs Hydra and writes logs and checkpoints. Other workers receive the same resolved configuration. Each trial in a sequential `-m` sweep creates and destroys its own process group. Multi-node runs require consistent code, data, and checkpoint paths across nodes. Only two CPU processes on one machine have been tested so far.

## CSV folds and volume review

Pass existing assignments with `data.fold_csv`. Training never re-splits a supplied CSV. The default detects `data/fold.csv` and selects all its folds if `fold` is omitted. Zero, one, sparse numbers, leading zeros and simple string IDs are supported, including unequal sizes. Each row is held out once and used for training in other folds. Keep test images separate. Optional `gen_fold.py` writes `data/fold.csv` with new folds always numbered from 1. Edit `gen_fold` in `configs/base.yaml` for `num_folds`, `seed`, `strategy`, input and output paths, and `overwrite` (default `false`). `strategy=keep` preserves imported fold IDs.

### Configure fold generation

Edit the `gen_fold` section in [base.yaml](configs/base.yaml), then run `python source/gen_fold.py`. Hydra overrides use `key=value` directly, without a `gen_fold.` prefix. For example, replace `--num-folds 4 --seed 7` with `num_folds=4 seed=7`. The starting fold is fixed at 1.

```yaml
gen_fold:
  input: null
  images: null
  data_dir: data
  output: ${data_dir}/fold.csv
  strategy: auto
  num_folds: 5
  seed: 42
  overwrite: false
```

Choose `input` for a CSV or `images` for an image directory, not both. Omit both for MNIST. `auto` uses labels for stratification and group or volume IDs to keep related samples together. For continuous targets, choose `kfold` or `group`. Use `overwrite=true` only to replace an existing output; the input CSV is protected.

### Train and review one fold

**Try one fold on CPU.** This example keeps the demo CSV separate from the auto-detected file. Use a fresh run directory each time.

```bash
test -f data/mnist_cv/fold.csv || python source/gen_fold.py num_folds=5 output=data/mnist_cv/fold.csv
mkdir -p logs
run_dir=$(mktemp -d logs/mnist_demo.XXXXXXXX)
python source/train.py data.fold_csv=data/mnist_cv/fold.csv fold=1 trainer.accelerator=cpu trainer.max_epochs=1 logger=csv oof=true hydra.run.dir=$run_dir
python source/analyze.py mode=errors cv_dir=$run_dir/fold_1 launch=false
```

In the run directory, `fold.csv` freezes the assignments and `evaluation.json` records the evaluation settings. Look in `fold_1/checkpoints/` for weights. `oof.csv` covers only the folds you ran; `oof_volume.csv` contains pooled predictions when volume aggregation is enabled.

```bash
# Existing folds: no generation or re-splitting
python source/train.py data.fold_csv=data/fold.csv fold=all
python source/train.py data.fold_csv=data/custom.csv data.columns.filepath=image data.columns.fold=cv data.columns.target=label fold=A,B

# Optional generation: choose one source and a fresh destination
python source/gen_fold.py --help
python source/gen_fold.py num_folds=5
python source/gen_fold.py images=data/classes output=data/classes.csv
python source/gen_fold.py input=images.csv strategy=group num_folds=4 output=data/groups.csv
python source/gen_fold.py input=existing.csv strategy=keep columns.fold=cv columns.filepath=image output=data/imported.csv
```

For ordinary images provide `filepath,fold,target`; paths are relative to the CSV and can serve as IDs when `sample_id` is omitted. Built-in MNIST needs only `sample_id,fold`. Example slice schema:

```csv
sample_id,filepath,fold,group_id,volume_id,slice_id,target,volume_target
S01,a/00.png,1,P1,V1,0,0,1
S02,a/01.png,1,P1,V1,1,1,1
S03,b/00.png,3,P2,V2,0,0,0
S04,b/01.png,3,P2,V2,1,0,0
```

Use globally unique `volume_id`, numeric `slice_id` and optional `group_id`. Without true slice labels omit the entire `target` column, use `volume_target` for weak supervision and choose a volume monitor. This is not multiple-instance learning; no slice accuracy is reported. Binary max/top-k pool the positive probability; multiclass scores are pooled per class and renormalized. Weighted means require `weight`. Binary volume AUC needs both classes in the validation fold. `oof.csv` retains individual rows; `oof_volume.csv` stores pooled predictions. Use `input_csv` for new images, not as an OOF substitute. Run folders and snapshots contain the CSV and may include private paths and identifiers.

```bash
# Slice training with volume validation and checkpoint selection
python source/train.py data.fold_csv=data/slices.csv fold=all aggregation=topk_mean top_k=3 metric=volume_acc model.net.output_size=2 hydra.run.dir=logs/slices
python source/analyze.py mode=errors level=volume cv_dir=logs/slices launch=false
python source/analyze.py mode=errors level=slice cv_dir=logs/slices/fold_1 confidence=0.95
python source/analyze.py mode=leakage data.fold_csv=data/slices.csv launch=false
python source/inference.py cv_dir=logs/slices input_csv=data/unseen.csv model.net.output_size=2

# Three neighboring slices or a native 3D input
python source/train.py data.fold_csv=data/slices.csv fold=1 data.input_type=2.5d model.net.input_size=2352 model.net.output_size=2 aggregation=mean metric=volume_auc
python -m pip install -e '.[volumes]'
python source/train.py data.fold_csv=data/volumes.csv fold=all model=volume data.input_type=3d 'data.image_size=[32,64,64]' hydra.run.dir=logs/volumes
python source/analyze.py mode=errors level=volume cv_dir=logs/volumes launch=false
python source/analyze.py mode=segmentation level=volume manifest=data/masks.csv 'spacing=[2,1,1]' tolerance=1 launch=false
```

Native 3D uses one `sample_id,filepath,fold,target` row per `[D,H,W]` NPY or optional NIfTI volume. The example resizes to 28³; null preserves native shape and requires equal shapes per batch. 2.5D takes previous/current/next slices in one volume and repeats boundaries. FiftyOne filters preview images. Open `index.html` in the report directory. The `viewer` column in `samples.csv` links to local scrollable HTML with central orthogonal sections and per-slice probability curves when available. Previews are not for measurement.

Segmentation review uses discrete `mask_path,prediction_path` masks from OOF or an external model. Select `mask_class` for multiclass masks. Use aligned native grids and contiguous slice IDs for reconstruction or supply 3D masks. HD95 pools bidirectional surface distances; Surface Dice counts boundary voxels without area weighting. `spacing` uses D,H,W or H,W order; by default NIfTI uses voxel sizes and other files use unit spacing. Two empty masks score Dice 1 and HD95 0. One empty mask yields undefined HD95 and is counted separately.

### Training commands

```bash
# All folds on CPU
python source/train.py fold=all oof=true trainer.accelerator=cpu logger=csv,swanlab

# Single fold on one GPU
python source/train.py fold=2 trainer=gpu oof=true seed=42

# Selected folds, sequential by default
python source/train.py fold=1,3 oof=true seed=42

# One independent fold per visible GPU
python source/train.py fold=1,3 parallel=true oof=true seed=42

# All folds on two GPUs, with remaining folds queued
CUDA_VISIBLE_DEVICES=0,1 python source/train.py fold=all parallel=true oof=true seed=42 logger=csv hydra.run.dir=logs/cv

# Two GPUs working together on each fold (DDP)
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp fold=all oof=true seed=42

# Review one fold
python source/analyze.py mode=errors cv_dir=logs/cv/fold_1 launch=false
```

Use `fold=1,3` without quotes, brackets or `-m`. `fold=all` selects every CSV fold. Training is sequential on CPU by default.

The terminal shows one live progress bar and keeps one summary per epoch. Add `callbacks.rich_progress_bar.live=false` to keep only the summaries. Displayed epochs start at 1; CSV epochs and checkpoint filenames still start at 0.

`parallel=true` uses visible CUDA GPUs automatically. Each GPU trains one independent fold at a time and picks up another when free. With one GPU the folds run sequentially. Each fold uses the full `data.batch_size` and has its own model, optimizer, logs and checkpoints under `fold_<id>/`. Do not combine this mode with `torchrun` or `trainer=ddp`: DDP trains the same fold across all GPUs.

For a fixed train/validation split, label rows `train` and `valid` in the fold column and run `fold=valid` only. Resume one fold at a time using its original CSV.

[OOF](source/oof.py) runs the selected checkpoint (final weights if none was saved) on the entire held-out fold on rank zero, except in `fast_dev_run`. The combined `oof.csv` contains original training IDs, folds, targets, predictions and class probabilities. `cv_results.csv` lists fold accuracies and checkpoint paths. `cv_summary.json` reports mean and population standard deviation across folds, pooled sample accuracy and coverage. Partial runs have `complete: false`. Use a new output directory for each experiment.

## FiftyOne sample review

[Analysis](source/analyze.py) is separate from training. Launch a temporary local FiftyOne dataset on port 5151 or add `launch=false` for reports only. Standard CSV analysis and PCA do not need FiftyOne. The installed command is `analyze_command`. Use real run directories in place of the examples.

```bash
python -m pip install -e ".[fiftyone]"
python source/analyze.py --help
python source/analyze.py mode=dataset
python source/analyze.py mode=oof cv_dir=logs/cv
python source/analyze.py mode=errors cv_dir=logs/cv/fold_1 confidence=0.95
python source/analyze.py mode=mistakes cv_dir=logs/cv
python source/analyze.py mode=hardness cv_dir=logs/cv
python source/analyze.py mode=compare runs=logs/a,logs/b
python source/analyze.py mode=duplicates
python source/analyze.py mode=leakage data.fold_csv=data/fold.csv launch=false
python source/analyze.py mode=leakage manifest=images.csv launch=false
python source/analyze.py mode=duplicates ckpt_path=logs/cv/fold_1/checkpoints/last.ckpt similarity=0.995
python source/analyze.py mode=embeddings ckpt_path=logs/cv/fold_1/checkpoints/last.ckpt method=umap
```

Reports are saved under `logs/analyze_<timestamp>/`: `samples.csv` contains the selected samples and available fold snapshot IDs; `summary.json` contains counts and full-run accuracy and confusion matrices (true rows, predicted columns). An empty selection does not open the app. No labels are changed.

- `oof` reads `oof.csv` from a CV root or single fold. `errors` sorts errors by confidence. `mistakes` ranks possible label issues by `1 - P(target)`; `hardness` ranks uncertainty by entropy. These are review scores, not proof of incorrect labels.
- `compare` displays disagreements only. Runs must match on sample IDs, labels, folds, class count and available data fingerprints. `pred_1`, `pred_2`, etc. follow the command order.
- Analysis first uses the run CSV when present. Otherwise the built-in example uses the official MNIST training pool and caches PNGs once under `data/analysis_cache`. For other images pass `manifest=images.csv`. IDs can be strings or integers; class labels are nonnegative integers. Paths are relative to the CSV. `fold` is required for leakage and `group_id` is optional.

```csv
sample_id,filepath,target,fold,group_id
0,images/a.png,1,0,subject_01
1,images/b.png,0,1,subject_02
```

- `duplicates` checks exact RGB pixels. `leakage` checks cross-fold pixel and group matches. Use the frozen CSV from the training run. Optional `similarity` adds nearest cosine matches from a single checkpoint (quadratic time); inspect candidates manually.
- `embeddings` saves aligned IDs, vectors and 2D coordinates in `features.npz`. Choose `method=pca`, `tsne` or `umap`. The [feature adapter](source/analysis/embeddings.py) uses `CSVImages` and the input to the final linear layer. Adapt it and use matching model settings for other architectures.

## Adapting to a new task

The model handles the forward pass only. Replace `source/dataset/`, `source/models/` and their Hydra configs, then change only the files relevant to your task:

| File | Responsibility | Configuration |
|---|---|---|
| [optimizer.py](source/engine/optimizer.py) | Trainable parameters, parameter groups and optimizer | `groups.optimizer` |
| [manifest.py](source/dataset/components/manifest.py) | Read sample IDs, fold assignments and group metadata | `data.columns` |
| [images.py](source/dataset/components/images.py) | Load 2D, 2.5D and 3D inputs | `data.input_type`, `data.image_size` |
| [aggregation.py](source/engine/aggregation.py) | Pool classification probabilities by volume | `aggregation`, `top_k` |
| [scheduler.py](source/engine/scheduler.py) | Learning-rate policy and stepping | `groups.scheduler` |
| [loss.py](source/engine/loss.py) | Build the loss on the target device | `groups.loss` |
| [metrics.py](source/engine/metrics.py) | Accumulate metrics from model outputs and targets, optionally across ranks | `groups.metric` |
| [engine.py](source/engine/engine.py) | Batch handling, training, validation and prediction conversion | `groups.trainer` |

`metric=accuracy` maximizes `val/acc` by default. `metric=loss` minimizes `val/loss`. Best scores, default early stopping, checkpoint selection and CV summaries follow `metric.monitor` and `metric.mode`. CSV columns expand automatically. `scheduler=plateau` independently tracks `scheduler.monitor` (default `val/loss`). Use `~scheduler` to disable scheduling.

```bash
python source/train.py optimizer=adamw optimizer.lr=0.0003 scheduler=cosine metric=loss loss.label_smoothing=0.1
python source/train.py fold=1,3 oof=true metric=loss logger=csv seed=42
```

On rank zero, OOF loads the selected weights and calls `valid_one_epoch(..., sync_dist=False)` directly; segmentation streams masks per batch. It processes the full unsharded fold regardless of validation batch limits. `fast_dev_run` skips OOF. Normal validation returns scores only. Custom meters implement `update(loss, logits, targets)` and `compute(sync_dist=True)`; do not run collectives when `sync_dist=False`. `cv/mean` averages fold scores, not pooled nonlinear metrics such as AUC.

`predict_one_epoch` and OOF share the task adapters. Classification uses softmax, scalar regression uses raw values. FiftyOne error analysis expects classification probabilities.

## Single-model and ensemble inference

[inference.py](source/inference.py) runs in one process. Select **one** of `cv_dir`, `ckpt_path`, or `ckpt_paths`. With `cv_dir`, it reads `checkpoints.json` even when `oof=false`, falling back to `cv_results.csv` for older runs. Use matching model settings. It averages class probabilities or scalar regression outputs.

```bash
# All recorded folds
python source/inference.py cv_dir=logs/cv output_file=logs/cv/predictions.csv

# One or several folds
python source/inference.py cv_dir=logs/cv 'folds=[1]' input_dir=images
python source/inference.py cv_dir=logs/cv 'folds=[1,2]' input_dir=images

# Explicit checkpoints
python source/inference.py ckpt_path=logs/cv/fold_1/checkpoints/last.ckpt
python source/inference.py 'ckpt_paths=[logs/cv/fold_1/checkpoints/last.ckpt,logs/cv/fold_2/checkpoints/last.ckpt]' input_dir=images
```

`cv_dir` accepts the run root or a single fold directory. For unseen images, use `input_csv` with the appropriate model and input columns; no fold labels are required. The saved `fold.csv` describes training data, not inference inputs. Use `input_csv` for 2.5D, 3D or volume aggregation. `input_dir` is a separate 28×28 grayscale MNIST adapter. With neither input, the default MNIST example predicts the official test set.

```bash
python source/inference.py cv_dir=logs/volumes model=volume input_csv=data/unseen.csv output_file=logs/volumes/predictions.csv
```

## Checkpoints and resume

For v0.7.0 CSV checkpoints, select the original fold and frozen CSV. For runs predating CSVs, replay the archived source and configuration instead of guessing a split. Use `inference.py` for prediction.

Training outputs go to `logs/<run_id>/fold_<id>/`. By default, `checkpoints/` stores every completed epoch. `best.json` beside `best.ckpt` records the zero-based `epoch`, displayed `epoch_number`, step, fold, monitor, score, validation loss and metrics from that check. Ties keep the earlier winner. `best.ckpt` tracks validation improvements, including mid-epoch checks (weights only). `last.ckpt` records each epoch end, even without validation. Use it for resume. `save_weights_only=true` disables full resume. Periodic archives use zero-based names, e.g. `epoch_004.ckpt` after five epochs. `keep_last_n` limits archives, not ranked checkpoints. Use a fresh directory for each run. `output_policy=overwrite` permits replacing artifacts; it does not clear stale files.

```bash
python source/train.py fold=1 trainer.max_epochs=1 hydra.run.dir=logs/example
python source/inference.py cv_dir=logs/example/fold_1
python source/train.py fold=1 data.fold_csv=logs/example/fold.csv ckpt_path=logs/example/fold_1/checkpoints/last.ckpt trainer.max_epochs=3
```

`max_epochs` sets the target total, not the number of additional epochs. Use the same network configuration for evaluation and resuming. A full native checkpoint includes the model, optimizer, scheduler, gradient scaler, epoch, global step, early stopping state, best scores, CSV split metadata, and main process random states. Training resumes at epoch boundaries only.

Older checkpoints may work for evaluation if `weights_only=True` can load them and the `state_dict` keys match. Resuming directly from a full legacy framework snapshot is not guaranteed. Never disable safe loading for untrusted files.

`logger=csv` writes `csv/metrics.csv` and `csv/hparams.yaml` under the output directory. Install `tensorboard` to use `logger=tensorboard`. W&B, MLflow, Aim, Comet, and legacy Neptune adapters load their SDKs on demand. They require the corresponding packages and services. SDKs read credentials from the environment. The template does not contact these services unless you select a remote logger.

## Where to find each feature

| Upstream feature | Local implementation |
| --- | --- |
| `train`, device placement, optimization, precision, gradient clipping | [train.py](source/train.py) and the epoch functions in [engine.py](source/engine/engine.py) |
| `LightningModule`, training, validation, optimizers | `MNISTModule(nn.Module)` in [model.py](source/models/model.py). The forward pass returns logits; the epoch functions compute loss and accuracy. |
| `LightningDataModule` | [dataset.py](source/dataset/dataset.py) + [loader.py](source/dataset/loader.py): `Subset` / `DataLoader` |
| `self.log`, `MeanMetric`, `Accuracy`, `MaxMetric` | `ClassificationMetrics` sums sample-weighted totals across processes before division and exposes `metrics` and `val/acc_best`. |
| `ModelCheckpoint`, `EarlyStopping`, Rich summaries and progress | [callbacks.py](source/engine/callbacks.py) counts validation checks for early stopping and checks top-k scores at validation time. |
| Logging and hyperparameters | [loggers.py](source/engine/loggers.py) and [logging.py](source/utils/logging.py). The entry points close loggers via `ExitStack`. |
| `seed_everything`, DDP, rank-zero logging | [seed.py](source/utils/seed.py), [distributed.py](source/engine/distributed.py) and [logging.py](source/utils/logging.py) |

The [network component](source/models/components/simple_dense_net.py) defines the layers. [model.py](source/models/model.py) defines only the model architecture. The [data component](source/dataset/components/transforms.py) handles image preprocessing, while native loaders use the saved CSV assignments.

This template implements the features used by the example, not a full compatibility layer. For a new task, update `source/dataset` and `source/models`, then adjust `groups.data` and `groups.model`. Each `_target_` points to an importable local class or PyTorch object.

## Verification

```bash
python -m pytest -q
python -m pytest -k "not slow"
ruff check .
ruff format --check .
```

Tests cover data splits, consistency between saved weights and OOF predictions, resumed versus uninterrupted training, early stopping, top-k checkpoints, logging, two-process CPU training, and Hydra/Optuna sweeps. GPU, TensorBoard, and W&B tests run when their requirements are available.

Migration references: [API index](https://lightning.ai/docs/pytorch/stable/optional-api/api), [Trainer](https://lightning.ai/docs/pytorch/stable/common/trainer.html), [Model](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html), [Data](https://lightning.ai/docs/pytorch/stable/data/datamodule.html), [Checkpointing](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.ModelCheckpoint.html), [Early stopping](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.EarlyStopping.html), [Logging](https://lightning.ai/docs/pytorch/stable/extensions/logging.html).

## Citation

If you use this native PyTorch template in your research, please cite the version you used:

```bibtex
@software{zan2026pytorchhydra,
  author  = {Zan, Zhuheng},
  title   = {{PyTorch Hydra Template}},
  year    = {2026},
  version = {0.8.1},
  url     = {https://github.com/jermmy19998/pytorch_hydra_template}
}
```
