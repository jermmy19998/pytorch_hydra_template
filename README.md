<h1 align="center">PyTorch Hydra Template For AI</h1>

<div align="center">

**English** | [简体中文](README.zh-CN.md)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Hydra](https://img.shields.io/badge/Config-Hydra_1.4_RC-89B8CD)](https://hydra.cc/)
[![Ruff](https://img.shields.io/badge/Code_style-Ruff-261230?logo=ruff)](https://docs.astral.sh/ruff/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit)](.pre-commit-config.yaml)
<br>

<a href="configs/logger/logger.yaml"><img src="docs/assets/wandb.svg" height="36" alt="Weights &amp; Biases"></a>&nbsp;&nbsp;
<a href="configs/logger/logger.yaml"><img src="docs/assets/swanlab.svg" height="36" alt="SwanLab"></a>&nbsp;&nbsp;
<a href="configs/jobs/jobs.yaml"><img src="docs/assets/fiftyone.png" height="36" alt="FiftyOne"></a>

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
python source/train.py data.fold_csv=data/demo/fold.csv fold=1 trainer.accelerator=cpu epochs=1 logger=csv hydra.run.dir="$run"
cat "$run/fold_1/checkpoints/best.json"
```

The selected weights default to `$run/fold_1/checkpoints/best.ckpt`. `best.json` records the filename, score and epoch. After all selected folds finish training, the main process loads each selected fold’s best checkpoint and predicts its entire validation split. A single-fold run reads only that fold. GrayAI `OOF(summary=True)` prints per-fold and total sample counts on `compute()`. Its `save()` writes `oof.csv` in each fold directory and the run directory.

Rows follow the selected fold order and then the manifest order. The columns are `id,fold,target,pred_0,pred_1,…`, with class probabilities in `pred_*`. For volume-only labels, the sample CSV omits `target` and the volume results are in `oof_volume.csv`. Numeric folds keep their IDs. Named folds receive consecutive numbers after the largest numeric fold ID. The manifest keeps the names and `analyze.py` restores them. Disabling best checkpoints skips OOF. It never falls back to `last`.

Set `model_checkpoint.extension` in [callbacks.yaml](configs/callbacks/callbacks.yaml) or pass `callbacks.model_checkpoint.extension=pt`. GrayAI `SaveCheckpoint` writes a plain `state_dict` for `.pt`, a model (`model`) and training components for `.ckpt`, or an inference module for `.torchscript` that loads with `torch.jit.load`. Inference and OOF only need the weight file.

For full resume, keep the matching `.resume` file alongside the weights, for example `last.ckpt` and `last.ckpt.resume`. Point `ckpt_path` at the weights as before. The companion file holds early stopping and RNG state, the data fingerprint and training state missing from the weight format. Weights saved with `save_weights_only: true` or at mid-epoch validation have no resume file.

## Customize classification

If the model already fits your data, change only the parts you need:

| File | What to change |
|---|---|
| [dataset.py](source/dataset/dataset.py) | Read images in `FoldDataset.read()` and integer labels in `target()`. |
| [train.yaml](configs/train.yaml) | Select a [loss](configs/loss) and [accuracy](configs/metric/metric.yaml) in `defaults`. |
| [GrayAI OOF](source/engine/engine.py) | Save held-out predictions in validation order and check coverage when merging folds. |
| [engine.py](source/engine/engine.py) | `forward_batch()` runs training and validation. `model_output()` and `predictions_from_logits()` also serve inference. |

A custom `data.dataset._target_` receives a manifest-ordered mapping of sample IDs to rows and a `transform`. Inference also passes `predict=True`. Keep validation and inference samples in manifest order. Directory inference supports grayscale and RGB images.

The project uses the [Hydra execution whitelist](https://hydra.cc/docs/advanced/execution_whitelist/). Review each new custom `_target_` and add its full Python path to `EXECUTION_WHITELIST` in [configs/__init__.py](configs/__init__.py). For a factory returning a callable, also allow the concrete type it returns.

[loss.py](source/engine/loss.py) creates the loss once per fold. Epoch loss is weighted by sample count. The `metric()` function in [metrics.py](source/engine/metrics.py) uses Hydra to create a fresh TorchMetrics `MulticlassAccuracy` from [metric.acc](configs/metric/metric.yaml) for each pass. The default `average: micro` measures the fraction of correct predictions. OOF accuracy is recomputed from the merged predictions.

The best checkpoint tracks `val/acc` by default. To select by validation loss, set `metric.monitor=val/loss metric.mode=min`. Both values are still logged unless you also remove `metric.acc`.

### Output conventions for a new task

The default example classifies 2D images. In [engine.py](source/engine/engine.py), `model_output()` takes a tensor directly, reads `logits` from a dictionary or takes the first element of a tuple or list. Change that selection once for training, validation and inference. When a loss needs multiple outputs, handle them in `forward_batch()`.

`train_one_epoch()` and `valid_one_epoch()` both return `(scores, loss, logits, targets)`. The default `scores` dictionary contains `acc` and is empty when metrics are disabled. The separate `loss` is the sample-weighted epoch mean. The training loop logs both, for example as `val/loss` and `val/acc`. For a custom score named `head/quality`, set `metric.monitor=val/head/quality` and choose `metric.mode` for early stopping and checkpoint selection.

`logits` and `targets` are detached CPU tensors concatenated in local batch order. Distributed training synchronizes scores and loss while each process keeps its own outputs. [OOF](source/engine/engine.py) and volume aggregation convert raw logits to probabilities with `predictions_from_logits()`. The standalone inference [CSV writer](source/dataset/io.py) keeps the `prediction` and `prob_*` columns.

## Data and training

Start with [train.yaml](configs/train.yaml). Each group has one YAML file. For example, add named losses in [loss/loss.yaml](configs/loss/loss.yaml). Choose components in `defaults`, set hyperparameters in `training` and configure devices, precision and runtime options in `trainer`. For example, `optimizer: adamw` selects [optimizer/optimizer.yaml](configs/optimizer/optimizer.yaml), with the learning rate set by `training.lr`. Leave `training.weight_decay` at `null` to inherit the optimizer default or set it to `0` to disable weight decay. The CLI accepts both `lr=0.01` and `training.lr=0.01`. Use the full path with `hydra.compose` in Python. Run `python source/train.py --cfg job --resolve -p optimizer` to inspect the effective AdamW settings.

Training, [inference](configs/jobs/jobs.yaml) and [export](configs/jobs/jobs.yaml) share the [model presets](configs/model). Training and inference also share [data](configs/data/data.yaml) and [transforms](configs/transforms/transforms.yaml). Inference inherits training batch size, worker count, device and precision. Inference and export inherit the selected model, class count and input dimensions. CLI overrides apply to one invocation. [Fold generation](configs/train.yaml) and training share the [column mapping](configs/schema/schema.yaml). Both read `training.seed` in `train.yaml`. Fold options live under `gen_fold`. A CLI override such as `seed=0` affects only that invocation and leaves existing fold assignments unchanged. Use `columns.filepath=image` for fold generation and `data.columns.filepath=image` for training.

Set `ckpt_path`, `oof`, `training.ema` and `training.swa` in [train.yaml](configs/train.yaml). The same file selects [callbacks](configs/callbacks) and sets the task name, run ID and tags. [Hydra settings](configs/hydra/hydra.yaml) control output directories and logging. In Python, import `CONFIG_DIR` from `configs` and call `hydra.compose(config_name="train")` inside `with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR)):`.

Prepare `data/fold.csv` and run `python source/train.py`. Select training components in [train.yaml](configs/train.yaml). The defaults are AdamW, cosine scheduling and CSV. Install `python -m pip install -e '.[swanlab]'` and select `logger=swanlab` for offline logging. Add `logger.swanlab.mode=online` for online logging.

Training displays the configuration with `grayai.utils.log_config` and hides Python warnings. The [logger presets](configs/logger/logger.yaml) select GrayAI’s `CSVLogger`, `SwanLabLogger` and `WandBLogger` through Hydra. Each fold stores train, validation and OOF metrics in `csv/metrics.csv` and hyperparameters in `csv/hparams.yaml` when CSV logging is enabled. OOF runs after training trackers close and writes to local CSV and cross-validation reports. The main process uses [GrayAI](https://graymedicalcomputinglaboratory.github.io/Gray/api/callbacks/index.html?lang=en) for model summaries and training progress. GrayAI also handles epoch timing, optional EMA updates, early stopping (`EarlyStopping`) and weight saving (`SaveCheckpoint`). The `callbacks` group controls early stopping and checkpointing. Use `logger=[]` to disable experiment tracking.

Select components in [train.yaml](configs/train.yaml) or override individual settings on the command line. For example, `model=resnet18` selects [pretrained ResNet18](configs/model/model.yaml) and keeps the configured learning rate, epoch count and logger. The first run may download weights.

```bash
python source/train.py model=resnet18
python source/train.py model=resnet18 fold=1 logger=csv
python source/train.py -m model=resnet18 lr=0.001,0.0001
python source/train.py --info defaults-tree
python source/train.py epochs=7 --cfg job --resolve -p scheduler
```

The [data preset](configs/data/data.yaml) uses `/schema/schema@_here_` to load column mappings under `data`. Accuracy (`acc`) is the default metric. When aggregation is enabled and only volume labels are available, validation and OOF compute metrics on complete volumes, extending the validation batch limit when needed. Fold generation shares the [Hydra logging configuration](configs/hydra/hydra.yaml) with training and inference. The console and `logs/gen_fold_<timestamp>/gen_fold.log` show the split strategy and per-fold counts. Set `hydra.run.dir` for logs and `output` for the CSV independently. Export uses the `cli` preset in [hydra/hydra.yaml](configs/hydra/hydra.yaml).

Hydra calls `timm.create_model` directly. Change the backbone with `model.model_name=resnet18`. The default uses one channel and no pretrained weights. Use `model=dense` for older dense checkpoints. Match the training architecture for inference and export, or pass `config=/path/to/resolved.yaml` for export.

**Already have a split?** Pass `data.fold_csv=PATH` directly. Training never reassigns folds. New splits start at 1; existing IDs such as `0`, `03` and `valid` are preserved. For a fixed `train`/`valid` split, run only `fold=valid`.

Paths are relative to the CSV. For file inputs, `sample_id` defaults to `filepath`. Supply a unique ID when several slices share one file.

```bash
python source/train.py data.fold_csv=data/demo/fold.csv fold=all lr=0.001 epochs=10 batch_size=128
```

<details>
<summary>CSV examples and fold generation</summary>

The defaults are `data=images` and `transforms=images`. CSV image paths bypass the indexed dataset. Grayscale images skip MNIST normalization. Set `indexed_dataset: null` in [schema.yaml](configs/schema/schema.yaml) to disable indexed samples. To use MNIST normalization, choose `transforms=mnist` for both training and inference. MNIST needs only `sample_id,fold`. For your own images, use zero-based `target` labels, set `num_classes` and match the model input shape.

Edit the Albumentations operations in [transforms.yaml](configs/transforms/transforms.yaml). Training uses `train.transforms`. Validation, OOF and inference use `valid.transforms`. Both share `resize` and `normalize` and finish with `ToTensorV2`. Flips are disabled by default. Set `transforms.train.transforms.0.p=0.5` for random horizontal flips.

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
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 source/train.py trainer.accelerator=gpu data.fold_csv=$folds fold=1 batch_size=128
CUDA_VISIBLE_DEVICES=0 python source/train.py data.fold_csv=$folds fold=all
CUDA_VISIBLE_DEVICES=0,1 python source/train.py data.fold_csv=$folds fold=1,2
CUDA_VISIBLE_DEVICES=0,1 python source/train.py data.fold_csv=$folds fold=all
python -m pip install -e '.[swanlab]'
python source/train.py data.fold_csv=$folds fold=1 logger=csv,swanlab scheduler=cosine scheduler.warmup_epochs=2 trainer.accumulate_grad_batches=4 ema=true
```

</details>

<details>
<summary>Group predictions for 2D images</summary>

Each image is processed independently. Keep each `volume_id` in one fold and supply `slice_id` and `volume_target`. Set `aggregation=mean` to average predictions per group.

```bash
python source/train.py data.fold_csv=data/slices.csv num_classes=2 aggregation=mean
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

Use `swa=true swa_start=3 swa_lr=0.0001` to let GrayAI average weights and take over learning rate scheduling from epoch 3. `swa_anneal_epochs` defaults to 10. Choose either EMA or SWA.

Both cosine and plateau use timm's linear warmup. Set `warmup_epochs` and `warmup_lr` under `_shared_` in [scheduler.yaml](configs/scheduler/scheduler.yaml). Warmup is off by default. With `warmup_epochs: 2`, the learning rate rises from `warmup_lr` to `training.lr` over the first two epochs. Cosine's `T_max` includes warmup and defaults to `training.epochs`. Use `scheduler.interval=step` to advance cosine after each successful optimizer update.

Resume from a full `last.ckpt` using the original split. `epochs` is the target total. `run.json` links weights to the local source snapshot. GrayAI saves each fold under `repro/snapshot/` and numbers subsequent snapshots. Only run trusted snapshots. Keep the original data, environment and weights separately.

```bash
fold="$run/fold_1"
# Extending epochs repositions the default cosine schedule at the completed step on the longer curve.
python source/train.py fold=1 data.fold_csv="$run/fold.csv" ckpt_path="$fold/checkpoints/last.ckpt" epochs=3 trainer.accelerator=cpu
python -m pip install -e '.[onnx]'
python source/export_onnx.py checkpoint="$fold/checkpoints/best.ckpt" output=model.onnx 'shape=[1,28,28]'
work=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_path"])' "$fold/run.json")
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
  model                 mobilenetv3_small_050 (timm) | resnet18 | dense (legacy 2D) | volume (3D)
  optimizer             adamw (default) | adam
  scheduler             cosine (default) | plateau; use '~scheduler' to disable
  loss                  cross_entropy (default)
  metric                accuracy
  callbacks             [early_stopping,model_checkpoint] | early_stopping | model_checkpoint | []
  logger                csv (default) | swanlab (offline) | wandb | []
                        logger=csv,swanlab combines loggers; -m sweeps them instead
  data                  images (CSV or indexed samples)
  transforms            images (default) | mnist (MNIST normalization)
  paths                 project
  hydra                 logging
```

</details>

<details>
<summary>Run and folds</summary>

```text
  training.seed          0..4294967295 (42), shared with gen_fold. Training also accepts null.
  training.fold          all (default) | 1 | [1,3] | 1,3 | A,B from the fold CSV
  training.epochs        positive epoch count (10)
  training.num_classes   number of classes (10)
  training.batch_size    global batch size (128), divisible by world size
  training.num_workers   loader worker count (0)
  training.lr            learning rate (0.001)
  training.weight_decay  null (optimizer default) or a non-negative number
  training.ema           bool (false), average after every optimizer update
  training.ema_decay     number in [0,1) (0.999)
  training.swa           bool (false), average at epoch end, mutually exclusive with EMA
  training.swa_start     first SWA epoch (1, one-based)
  training.swa_lr        GrayAI SWALR target (training.lr)
  training.swa_anneal_epochs  epochs to reach swa_lr (10)
  CLI shorthand          omit training. for any of the above, or use workers= for num_workers

  project_name          shared SwanLab and W&B project name (torch-hydra-template)
  transforms.resize.height, transforms.resize.width    follow data.image_size
  transforms.normalize._target_             ToFloat (images) or Normalize (mnist)
  transforms.normalize.mean, transforms.normalize.std   MNIST normalization
  transforms.train.transforms              ordered Albumentations operations
  transforms.train.transforms.0.p          horizontal flip probability (0)
  transforms.train.transforms.1.p          vertical flip probability (0)
  transforms.valid.transforms              validation, OOF and inference
  data.transforms       inherits transforms
  snapshot              bool (true); save source and resolved settings per fold
  strict_resume         bool (true), check active settings and world size in addition to the fold manifest
  hash_files            bool (false), include file contents in the digest once per run (requires filepath)
  output_policy         error (default) | overwrite; use a fresh directory for resume
  ckpt_path             null (default) | checkpoint path; resume one split only
  gen_fold.input, gen_fold.images, gen_fold.output   CSV, image folder and output path
  gen_fold.strategy     auto | keep | kfold | stratified_kfold | group | stratified_group
  gen_fold.num_folds    number of folds (5)
  gen_fold.overwrite    bool (false)
  tags                  string list ([]); e.g. 'tags=[baseline,aug]'
  task_name             string (train); controls the log filename
  run_id                string (generated from time, model, metric, seed, LR and batch size)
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
  data.input_type            2d (default) | rgb
  data.image_size            28 (default) | positive integer | [H,W]
  CSV column overrides       null (canonical name) or original header for each key:
                             data.columns.sample_id, data.columns.filepath, data.columns.fold,
                             data.columns.target, data.columns.group_id, data.columns.volume_id,
                             data.columns.slice_id, data.columns.volume_target, data.columns.weight
  data.batch_size            positive global integer (128), divisible by world size
  data.num_workers           integer >= 0 (0)
  data.pin_memory            bool (false)
  model.model_name           timm architecture (mobilenetv3_small_050)
  model.pretrained           bool (false)
  data.in_chans              input channels (1)
  model.in_chans             inherits data.in_chans
  model.num_classes          inherits training.num_classes during training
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
  trainer.check_val_every_n_epoch  positive integer (1)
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
  trainer.log_epoch_time         bool (false), log elapsed seconds per epoch
```

</details>

<details>
<summary>Optimization and metrics</summary>

```text
  optimizer.lr              number >= 0 (0.001)
  optimizer.weight_decay    number >= 0 (adam: 0.0, adamw: 0.01)
  scheduler.sched           timm schedule selected by the preset (cosine or plateau)
  scheduler.interval        epoch (default) | step (cosine only, per optimizer update)
  scheduler.warmup_epochs   non-negative integer (0); less than T_max for cosine
  scheduler.warmup_lr       initial warmup LR (0.000001)
  scheduler.min_lr          minimum LR (0.0)
  scheduler.monitor         plateau: logged metric key (val/loss)
  scheduler.mode            plateau: min (default) | max
  scheduler.factor          plateau: multiplier in [0,1) (0.1)
  scheduler.patience        plateau: integer >= 0 (10)
  scheduler.T_max           cosine: positive integer (epochs)
  loss.label_smoothing      number in [0,1] (0.0)
  metric.monitor            val/acc (default) | val/loss | val/<metric path>
  metric.mode               max (default) | min
  metric.acc.average        micro (sample accuracy)
```

</details>

<details>
<summary>Callbacks</summary>

```text
  callbacks.model_checkpoint.dirpath           directory (output_dir/checkpoints) | null
  callbacks.model_checkpoint.filename          name template without extension (best) | null
  callbacks.model_checkpoint.extension         ckpt (default) | pt | torchscript for best, last and archives
  callbacks.model_checkpoint.monitor           logged key (metric.monitor) | null
  callbacks.model_checkpoint.mode              min | max (metric.mode)
  callbacks.model_checkpoint.save_top_k        -1 (all) | 0 (none) | positive integer (1)
  callbacks.model_checkpoint.save_last         bool (true) | null (off)
  callbacks.model_checkpoint.save_weights_only bool (false); true prevents full resume
  callbacks.model_checkpoint.every_n_epochs    N >= 1 (1, every epoch) | null (off)
  callbacks.model_checkpoint.keep_last_n       null (unlimited) | N >= 1; keep N archives
  callbacks.model_checkpoint.auto_insert_metric_name  bool (false)
  +callbacks.model_checkpoint.verbose           bool (false)
  callbacks.early_stopping.monitor             logged key (metric.monitor); required standalone
  callbacks.early_stopping.mode                min | max (metric.mode)
  callbacks.early_stopping.patience            integer >= 0 (100 validation checks)
  callbacks.early_stopping.min_delta           number (0.0)
  +callbacks.early_stopping.strict              bool (true)
  +callbacks.early_stopping.check_finite        bool (true)
  callbacks.early_stopping.stopping_threshold  null (off) | number
  +callbacks.early_stopping.divergence_threshold  null (off) | number
  callbacks.early_stopping.check_on_train_epoch_end  null (auto) | true | false
  +callbacks.early_stopping.verbose             bool (false)
```

</details>

<details>
<summary>Logger fields: select the matching logger first; external SDKs are optional</summary>

```text
  logger.csv.save_dir                  directory (paths.output_dir)
  logger.csv.name                      subdirectory (csv/)
  logger.csv.prefix                    string (empty)
  logger.swanlab.mode                  offline (default) | online | local | disabled
  logger.swanlab.project               inherits project_name
  logger.swanlab.name                  string | null (auto)
  logger.swanlab.workspace             string | null (default)
  logger.swanlab.log_dir               directory (output_dir/swanlog)
  logger.swanlab.tags                  string list (tags)
  logger.swanlab.job_type              string (task_name)
  logger.wandb.save_dir                directory (paths.output_dir)
  logger.wandb.offline                 bool (false)
  logger.wandb.id                      string | null (new run)
  logger.wandb.project                 inherits project_name
  logger.wandb.group                   string (empty)
  logger.wandb.tags                    string list ([])
  logger.wandb.job_type                string (empty)
```

</details>

<details>
<summary>Paths and custom components</summary>

```text
  paths.root_dir             project directory (PROJECT_ROOT)
  paths.data_dir             dataset directory (root_dir/data)
  paths.log_dir              experiment directory (root_dir/logs)
  paths.output_dir           runtime output directory; prefer hydra.run.dir
  data.dataset._target_, data.loader._target_,
  model._target_, optimizer._target_,
  scheduler._target_, loss._target_, metric.acc._target_, callbacks.<name>._target_,
  logger.<name>._target_     approved Python class or factory with target-specific arguments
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
  -cn, --config-name NAME    select a config (train)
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
  version = {0.13.0},
  url     = {https://github.com/jermmy19998/pytorch_hydra_template}
}
```

> **Attribution:** This project is adapted from [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) and retains the upstream [MIT license and copyright notice](LICENSE). This native PyTorch version is maintained independently. Its releases are not upstream releases.
