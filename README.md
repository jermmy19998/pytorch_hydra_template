<h1 align="center">PyTorch Hydra Template For AI</h1>

<div align="center">

**English** | [简体中文](README.zh-CN.md)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Hydra](https://img.shields.io/badge/Config-Hydra_1.3-89B8CD)](https://hydra.cc/)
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

An **image classification** template built with native PyTorch and Hydra. The training and validation loops live in [engine.py](source/engine/engine.py). No Lightning required.

## Complete a new task with AI

1. Choose the [English](prompt_EN.md) or [Chinese](prompt_CN.md) prompt. Describe your data, existing splits, deliverables, acceptance criteria and runtime budget in the same language. Send the brief directly or create `TASK.md` or `TASK.zh-CN.md`.
2. Open the repository in your coding assistant and provide anonymized samples. Ask the assistant to follow the selected prompt and verify each acceptance criterion.
3. Review the diff, results and any unverified items against the brief.

## Quick start

Run these commands in Linux Bash. Choose **uv** or **Conda**.

```bash
git clone https://github.com/jermmy19998/pytorch_hydra_template.git
cd pytorch_hydra_template
```

**uv**

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -e '.[dev]'
```

<details>
<summary>Conda alternative</summary>

```bash
conda env create -f environment.yaml
conda activate torch-hydra
```

</details>

**Train one MNIST fold on CPU.** The first command downloads MNIST if needed and creates five folds in a separate directory. Keep `run` set for the examples below.

```bash
test -f data/demo/fold.csv || python source/gen_fold.py output=data/demo/fold.csv
mkdir -p logs
run=$(mktemp -d logs/mnist.XXXXXXXX)
python source/train.py data.fold_csv=data/demo/fold.csv fold=1 trainer=cpu epochs=1 logger=csv hydra.run.dir="$run"
cat "$run/fold_1/checkpoints/best.json"
```

The selected weights are in `$run/fold_1/checkpoints/best.ckpt`. `best.json` records the score and epoch. `$run/oof.csv` contains out-of-fold predictions for the held-out samples.

## Customize classification

If the model already fits your data, change only the parts you need:

| File | What to change |
|---|---|
| [dataset.py](source/dataset/dataset.py) | Read images in `FoldDataset.read()` and integer labels in `target()`. |
| [train.yaml](configs/train.yaml) | Set the loss and TorchMetrics targets under `groups.loss` and `groups.metric`. |
| [oof.py](source/engine/oof.py) | Save held-out predictions in validation order and check coverage when merging folds. |
| [engine.py](source/engine/engine.py) | `forward_batch()` runs training and validation. `model_output()` and `predictions_from_logits()` also serve inference. |

A custom `data.dataset._target_` receives a manifest-ordered mapping of sample IDs to rows and a `transform`. Inference also passes `predict=True`. Keep validation and inference samples in manifest order. Directory inference supports grayscale and RGB images.

Training, validation and OOF use separate metric states. Loss is weighted by batch size. To keep accuracy, add macro F1 and select checkpoints by F1, run

```bash
python source/train.py fold=1 '+metric.metrics.f1={_target_:torchmetrics.classification.MulticlassF1Score,num_classes:10,average:macro}' metric.monitor=val/f1
```

## Data and training

Edit [train.yaml](configs/train.yaml) for hyperparameters and augmentation. Set the model, trainer, optimizer, scheduler, loss, metrics and callbacks under `groups` and select presets in `defaults`. [base.yaml](configs/base.yaml) holds data, paths, runtime options, logging and experiments. [inference.yaml](configs/inference.yaml) holds inference settings.

The training CLI uses the `train_job` configuration registered in [configs/__init__.py](configs/__init__.py). Use `hydra.compose(config_name="train_job")` in Python to load only the selected presets.

Hydra calls `timm.create_model` directly. Change the backbone with `model.model_name=resnet18`. The default uses one channel and no pretrained weights. Use `model=dense` for older dense checkpoints. Match the training architecture for inference and export, or pass `config=/path/to/resolved.yaml` for export.

**Already have a split?** Pass `data.fold_csv=PATH` directly. Training never reassigns folds. New splits start at 1; existing IDs such as `0`, `03` and `valid` are preserved. For a fixed `train`/`valid` split, run only `fold=valid`.

Paths are relative to the CSV. For file inputs, `sample_id` defaults to `filepath`. Supply a unique ID when several slices share one file.

```bash
python source/train.py data.fold_csv=data/demo/fold.csv fold=all lr=0.001 epochs=10 batch_size=128
```

<details>
<summary>CSV examples and fold generation</summary>

MNIST needs only `sample_id,fold`. For your own images, use zero-based `target` labels, set `num_classes` and match the model input shape.

**Generate `fold.csv`**: `gen_fold.py` writes a new file beside the input CSV without editing it. It preserves the original headers, row and column order, values and relative paths, appending only `fold` numbered from `1` to `num_folds`. For a `train.csv` with header `id,image,label`, the output looks like this:

```csv
id,image,label,fold
001,images/a.png,0,1
002,images/b.png,1,2
```

Column aliases only affect reading, so pass the same mappings for training. Use `group` to keep related samples together, `kfold` for random splits or `keep` to retain existing assignments. Replacing an existing output requires `overwrite=true`.

```bash
python source/gen_fold.py input=data/train.csv columns.sample_id=id columns.filepath=image columns.target=label num_folds=5
python source/train.py data.fold_csv=data/fold.csv data.columns.sample_id=id data.columns.filepath=image data.columns.target=label num_classes=2 fold=all
```

</details>

<details>
<summary>Multiple GPUs, schedules and experiment tracking</summary>

Each visible GPU trains one fold at a time in the requested order. With two GPUs and five folds, GPU 0 trains folds 1, 3 and 5, and GPU 1 trains folds 2 and 4. Each fold uses its own batch size and checkpoints.

Hugging Face Accelerate DDP trains one fold at a time across all selected GPUs. Set a global batch size divisible by the GPU count. Validation, checkpoints and OOF run on the main process. Use `trainer.precision` for AMP.
```bash
folds=data/demo/fold.csv
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 source/train.py trainer=gpu data.fold_csv=$folds fold=1 batch_size=128
CUDA_VISIBLE_DEVICES=0 python source/train.py data.fold_csv=$folds fold=all
CUDA_VISIBLE_DEVICES=0,1 python source/train.py data.fold_csv=$folds fold=1,2
CUDA_VISIBLE_DEVICES=0,1 python source/train.py data.fold_csv=$folds fold=all
python -m pip install -e '.[swanlab]'
python source/train.py data.fold_csv=$folds fold=1 logger=csv,swanlab scheduler=cosine scheduler.warmup_epochs=2 trainer.accumulate_grad_batches=4 ema=true
```

</details>

<details>
<summary>2.5D slices and 3D volumes</summary>

For slice classification, keep each `volume_id` in one fold and supply `slice_id` and `volume_target`. Use one row per `[D,H,W]` volume for 3D classification. Install `.[volumes]` for NIfTI.

```bash
python source/train.py data.fold_csv=data/slices.csv data.input_type=2.5d model.in_chans=3 num_classes=2 aggregation=mean metric=volume_acc
python source/train.py data.fold_csv=data/volumes.csv model=volume data.input_type=3d 'data.image_size=[32,64,64]'
```

</details>

## Inference and error analysis

Inference defaults to the MNIST test set. For external images, pass `input_csv` and match the training model and `num_classes`. FiftyOne ranks mistakes by descending confidence. Use `mode=all` for all samples, `launch=false` for metrics and the first ten IDs without the App, or `level=volume` to review a middle slice per volume.

```bash
python source/inference.py cv_dir="$run" output_file="$run/predictions.csv"
python -m pip install -e '.[fiftyone]'
python source/analyze.py cv_dir="$run"
python source/analyze.py cv_dir="$run" fold=1 launch=false
```

<details>
<summary>Ensemble inference</summary>

```bash
python source/inference.py cv_dir=logs/cv 'folds=[1,3]' input_dir=images
python source/inference.py cv_dir=logs/cv input_csv=data/unseen.csv num_classes=2
```

</details>

<details>
<summary>Resume, replay and export</summary>

Resume from a full `last.ckpt` using the original split. `epochs` is the target total. `run.json` links weights to the local source snapshot. Only unpack trusted snapshots; keep the original data, environment and weights separately.

```bash
fold="$run/fold_1"
python source/train.py fold=1 data.fold_csv="$run/fold.csv" ckpt_path="$fold/checkpoints/last.ckpt" epochs=3 trainer=cpu
python -m pip install -e '.[onnx]'
python source/export_onnx.py checkpoint="$fold/checkpoints/best.ckpt" output=model.onnx 'shape=[1,28,28]'
archive=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_path"])' "$fold/run.json")
work=$(mktemp -d)
python -m zipfile -e "$archive" "$work"
(cd "$work" && python source/train.py --config-name replay)
```

</details>

## Help and configuration

```bash
python source/train.py --help
python source/train.py --cfg job
python source/gen_fold.py --help
python source/inference.py --help
python source/analyze.py --help
python source/export_onnx.py --help
```

<details>
<summary>Full training reference: defaults, options and ranges</summary>

<details>
<summary>Presets</summary>

```text
  model                 default (timm) | dense (legacy 2D) | volume (3D)
  trainer               default | cpu | gpu | mps
  optimizer             adam (default) | adamw
  scheduler             plateau (default) | cosine; use '~scheduler' to disable
  loss                  cross_entropy (default)
  metric                accuracy (default) | loss |
                        volume_acc | volume_auc (binary) | volume_loss
  callbacks             default | none | model_checkpoint | early_stopping |
                        model_summary | rich_progress_bar
  logger                omitted (off) | csv | swanlab | wandb
                        logger=csv,swanlab combines loggers; -m sweeps them instead
  experiment            omitted | example (overrides several training defaults)
  paths, extras, hydra  default; local=default is optional and machine-specific
```

</details>

<details>
<summary>Run and folds</summary>

```text
  lr, epochs, workers   positive learning rate (0.001), epoch count (10), workers >= 0 (0)
  batch_size            batch size per fold (128)
  num_classes           number of classes (10 for MNIST)
  transforms.grayscale.mean, transforms.grayscale.std   grayscale normalization
  transforms.rgb._target_                  RGB preprocessing (Identity)
  transforms.train.transforms              ordered torchvision v2 operations
  transforms.train.transforms.0.p          horizontal flip probability (0)
  transforms.train.transforms.1.p          vertical flip probability (0)
  transforms.valid._target_                validation, OOF and inference (Identity)
  data.transforms       inherits transforms
  ema                   bool (false); average after every optimizer update
  ema_decay             number in [0,1) (0.999)
  swa                   bool (false); average at epoch end; mutually exclusive with ema
  swa_start             first SWA epoch (1, one-based)
  snapshot              bool (true); archive source and resolved settings per fold
  strict_resume         bool (true), check active settings and world size in addition to the fold manifest
  hash_files            bool (false), include file contents in the digest once per run (requires filepath)
  output_policy         error (default) | overwrite; use a fresh directory for resume
  ckpt_path             null (default) | checkpoint path; resume one split only
  objective             metric key for the objective (loss) or null
  seed                  integer (42) | null to skip global seeding
  tags                  string list ([]); e.g. 'tags=[baseline,aug]'
  task_name             string (train); controls the log filename
  run_id                string (generated from time, model, metric, seed, LR and batch size)
  fold                  all (default) | 1 | [1,3] | 1,3 | A,B; use IDs from the CSV
                        Run python source/gen_fold.py first if you have no CSV.
  aggregation           none (default) | mean | max | topk_mean | weighted_mean | vote
  top_k                 positive integer (5); topk_mean uses up to this many slices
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
  data.image_size            28 (default) | positive integer | null (native) | [H,W] | [D,H,W] (3d)
  CSV column overrides       null (canonical name) or original header for each key:
                             data.columns.sample_id, data.columns.filepath, data.columns.fold,
                             data.columns.target, data.columns.group_id, data.columns.volume_id,
                             data.columns.slice_id, data.columns.volume_target, data.columns.weight
  data.batch_size            positive global integer (128), divisible by world size
  data.num_workers           integer >= 0 (0)
  data.pin_memory            bool (false)
  model.model_name           timm architecture (mobilenetv3_small_050)
  model.pretrained           bool (false)
  model.in_chans             input channels (1)
  model.num_classes          inherits num_classes
  model.input_size       positive integer (784 for MNIST)
  model.lin1_size        positive integer (64)
  model.lin2_size        positive integer (128)
  model.lin3_size        positive integer (64)
  model.output_size      positive integer (10 classes for MNIST)
```

</details>

<details>
<summary>Trainer</summary>

```text
  trainer.accelerator              auto (default) | cpu | gpu | cuda | mps
  trainer.min_epochs               integer >= 0 (1); early stopping lower bound
  trainer.max_epochs               positive integer (10)
  trainer.check_val_every_n_epoch  positive integer (1)
  trainer.default_root_dir         directory (paths.output_dir)
  trainer.compile                  bool (false)
  trainer.deterministic            bool (false); takes priority over benchmark
  trainer.benchmark                bool (false); cuDNN benchmarking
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
  metric.monitor            val/acc | val/loss | custom val/<key>
                            val/volume_acc | val/volume_auc | val/volume_loss
  metric.mode               max (accuracy) | min (loss)
  metric.metrics.acc.average  micro (sample accuracy)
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
```

</details>

<details>
<summary>Paths, display and custom components</summary>

```text
  paths.root_dir             project directory (PROJECT_ROOT)
  paths.data_dir             dataset directory (root_dir/data)
  paths.log_dir              experiment directory (root_dir/logs)
  paths.output_dir           runtime output directory; prefer hydra.run.dir
  extras.ignore_warnings     bool (false)
  extras.enforce_tags        bool (false)
  extras.print_config        bool (true)
  data.dataset._target_, data.loader._target_,
  model._target_, optimizer._target_,
  scheduler._target_, loss._target_, metric.metrics.<name>._target_, callbacks.<name>._target_,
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
```

</details>

<details>
<summary>Command flags</summary>

```text
  -h, --help                 Hydra config groups and current settings
  -c, --cfg job|hydra|all    show configuration without running; --resolve expands values
  -p, --package NAME         select a config subtree with --cfg
  -r, --run                  single run (default)
  -m, --multirun             sweep, e.g. -m optimizer.lr=0.001,0.003
  -cp, --config-path PATH    replace the config search path
  -cn, --config-name NAME    select a config (train_job)
  -cd, --config-dir PATH     add a config directory
  -i, --info                 all | config | defaults | defaults-tree | plugins | searchpath
  -sc, --shell-completion    install=bash | uninstall=bash | install=fish | uninstall=fish
  --experimental-rerun PATH  rerun a saved Hydra job
  --version                  Hydra version
  --hydra-help               Hydra flags and plugin-specific groups
```

</details>

</details>

## Citation

```bibtex
@software{zan2026pytorchhydra,
  author  = {Zan, Zhuheng},
  title   = {{PyTorch Hydra Template For AI}},
  year    = {2026},
  version = {0.11.0},
  url     = {https://github.com/jermmy19998/pytorch_hydra_template}
}
```

> **Attribution:** This project is adapted from [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) and retains the upstream [MIT license and copyright notice](LICENSE). This native PyTorch version is maintained independently. Its releases are not upstream releases.
