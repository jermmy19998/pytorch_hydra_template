<h1 align="center">PyTorch Hydra Template · v0.9.0</h1>

<div align="center">

[English](README.md) | **简体中文**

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

用原生 PyTorch 和 Hydra 训练**分类、回归、二维语义分割和目标检测**模型。四种任务共用 [train_one_epoch 和 valid_one_epoch](source/engine/engine.py)，不依赖 Lightning。

## 快速开始

以下命令在 Linux Bash 中运行。安装环境时，**uv 和 Conda 二选一**。

```bash
git clone https://github.com/jermmy19998/pytorch_hydra_template.git
cd pytorch_hydra_template
```

**uv**

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -e '.[dev,search]'
```

<details>
<summary>使用 Conda 安装</summary>

```bash
conda env create -f environment.yaml
conda activate torch-hydra
```

</details>

**用 CPU 训练一折 MNIST。** 首次运行会按需下载 MNIST，并在独立目录生成五折划分。后续示例沿用同一终端中的 `run` 变量。

```bash
test -f data/demo/fold.csv || python source/gen_fold.py output=data/demo/fold.csv
mkdir -p logs
run=$(mktemp -d logs/mnist.XXXXXXXX)
python source/train.py data.fold_csv=data/demo/fold.csv fold=1 trainer=cpu epochs=1 logger=csv hydra.run.dir="$run"
cat "$run/fold_1/checkpoints/best.json"
```

最佳权重在 `$run/fold_1/checkpoints/best.ckpt`，`best.json` 记录分数和轮次。`$run/oof.csv` 保存验证折的折外预测。

## 接入新任务

先按输出类型选择 `task=classification`、`regression`、`segmentation` 或 `detection`。模型和输出格式兼容时，只需在下面四个文件里改有差异的部分：

| 文件 | 修改位置 |
|---|---|
| [`<task>_dataset.py`](source/dataset/classification_dataset.py) | 按任务改 `read()`、`target()` 或 `prepare()`；检测还可以改 `collate_fn`。 |
| [loss.py](source/engine/loss.py) | `build_loss()` 返回损失函数。 |
| [metrics.py](source/engine/metrics.py) | `build_meter()` 返回指标构造函数。指标实现 `update(loss, outputs, targets)` 和 `compute(sync_dist=True)`。 |
| [`<task>_engine.py`](source/engine/classification_engine.py) | 训练和验证共用 `forward_batch()`，推理也复用 `model_output()` 和 `predictions_from_logits()`。 |

OOF 直接调用 `valid_one_epoch()`。如果 `compute()` 返回 `error_rate`，命令行加 `metric.monitor=val/error_rate metric.mode=min` 即可按最低错误率保存最佳权重。

## 数据与训练

常调的超参数和数据增强放在 [train.yaml](configs/train.yaml)，模型、日志和 `gen_fold` 等预设放在 [base.yaml](configs/base.yaml)。命令行覆盖只对本次运行生效。

**已有分折表就直接传 `data.fold_csv=路径`**，训练不会重新分折。新划分从 1 开始，已有的 `0`、`03`、`valid` 等编号原样保留。固定划分为 `train` 和 `valid` 时，只跑 `fold=valid`。

文件路径相对于 CSV。省略 `sample_id` 时默认使用 `filepath`，同一文件的多个切片需各自指定唯一 ID。分割和检测的 `num_classes` 包含背景类别 0。

| 任务 | CSV 列 | 默认指标 |
|---|---|---|
| `classification` | `sample_id,filepath,fold,target` | Accuracy |
| `regression` | `sample_id,filepath,fold,target` | MAE |
| `segmentation` | `sample_id,filepath,fold,mask_path` | Dice |
| `detection` | `sample_id,filepath,fold,boxes,labels` | COCO mAP |

```bash
python source/train.py data.fold_csv=data/demo/fold.csv fold=all lr=0.001 epochs=10 batch_size=128
python source/train.py task=regression data.fold_csv=data/demo/fold.csv fold=1
python source/train.py task=segmentation data.fold_csv=data/seg.csv num_classes=2 transforms.horizontal_flip=0.5
python source/train.py task=detection data.fold_csv=data/det.csv num_classes=2 batch_size=2
```

<details>
<summary>CSV 示例与分折命令</summary>

内置 MNIST 只需 `sample_id,fold`。外部图片要匹配模型输入尺寸。分割掩码必须与原图对齐，单通道像素值就是类别 ID。检测框使用原图像素坐标 `[x1,y1,x2,y2]`，标签从 1 开始，负样本写 `[],[]`。每个验证折至少需要一个标注目标。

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

有关联的样本用 `group` 保持同折，无分组回归用 `kfold`，导入已有划分用 `keep`。生成器默认不覆盖已有输出，除非指定 `overwrite=true`。

```bash
python source/gen_fold.py input=data/images.csv strategy=group num_folds=5 seed=42
python source/gen_fold.py input=data/existing.csv strategy=keep columns.fold=cv columns.filepath=image output=data/imported.csv
```

</details>

<details>
<summary>多卡训练、学习率调度与实验记录</summary>

`parallel=true` 让每张可见 GPU 独立训练一折；`torchrun` 让多张 GPU 合作训练同一折。两者不能混用。DDP 的全局批大小须能被进程数整除。

```bash
folds=data/demo/fold.csv
CUDA_VISIBLE_DEVICES=0,1 python source/train.py data.fold_csv=$folds fold=1,3 parallel=true
torchrun --standalone --nproc-per-node=2 source/train.py data.fold_csv=$folds trainer=ddp fold=all
python -m pip install -e '.[swanlab]'
python source/train.py data.fold_csv=$folds fold=1 logger=csv,swanlab scheduler=cosine scheduler.warmup_epochs=2 trainer.accumulate_grad_batches=4 ema=true
```

</details>

<details>
<summary>2.5D 切片与 3D 体数据</summary>

切片分类时，同一 `volume_id` 必须在同一折，并提供 `slice_id` 和 `volume_target`。原生 3D 分类按 `[D,H,W]` 整卷读取，每卷一行。NIfTI 需要安装 `.[volumes]`。

```bash
python source/train.py data.fold_csv=data/slices.csv data.input_type=2.5d model.net.input_size=2352 num_classes=2 aggregation=mean metric=volume_acc
python source/train.py data.fold_csv=data/volumes.csv model=volume data.input_type=3d 'data.image_size=[32,64,64]'
```

</details>

## 推理与错误分析

推理默认使用 MNIST 测试集。其他任务请指定训练时的 `task`、`num_classes` 和 `input_csv`。FiftyOne 从实验目录读取 `evaluation.json`、`fold.csv` 和 `oof.csv`，按训练任务评估分类、回归、分割或检测。默认 `mode=errors` 按错分置信度、回归绝对误差、分割准确率（从低到高）或误检加漏检数排列错例。`mode=all` 查看全部样本。`launch=false` 打印筛选前的指标和视图前 10 个样本 ID，仍需安装 FiftyOne。`level=volume` 读取 `oof_volume.csv`，用中间切片展示整卷分类结果，不计算 3D 分割指标。

```bash
python source/inference.py cv_dir="$run" output_file="$run/predictions.csv"
python -m pip install -e '.[fiftyone]'
python source/analyze.py cv_dir="$run"
python source/analyze.py cv_dir="$run" fold=1 launch=false
```

<details>
<summary>多折集成与检测推理</summary>

```bash
python source/inference.py cv_dir=logs/cv 'folds=[1,3]' input_dir=images
python source/inference.py task=detection cv_dir=logs/det input_csv=data/unseen.csv
```

</details>

<details>
<summary>续训、快照复现与导出</summary>

续训使用完整的 `last.ckpt` 和原划分，`epochs` 是目标总轮数。`run.json` 记录权重和本地源码快照的位置。只解压可信快照，原数据、环境和权重需另行保留。

```bash
fold="$run/fold_1"
python source/train.py fold=1 data.fold_csv="$run/fold.csv" ckpt_path="$fold/checkpoints/last.ckpt" epochs=3 trainer=cpu
python -m pip install -e '.[onnx]'
python source/export_onnx.py "$fold/checkpoints/best.ckpt" model.onnx --shape 1 28 28
archive=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_path"])' "$fold/run.json")
work=$(mktemp -d)
python -m zipfile -e "$archive" "$work"
(cd "$work" && python source/train.py --config-name replay)
```

</details>

## 帮助与参数

```bash
python source/train.py --help
python source/train.py task=segmentation --cfg job
python source/gen_fold.py --help
python source/inference.py --help
python source/analyze.py --help
python source/export_onnx.py --help
```

<details>
<summary>完整训练参数表：默认值、可选项与范围</summary>

<details>
<summary>配置预设</summary>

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
<summary>实验与交叉验证</summary>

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
<summary>数据集与模型</summary>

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
<summary>设备、精度与训练控制</summary>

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
<summary>优化器、调度器、损失与指标</summary>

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
<summary>进度条、模型保存与早停</summary>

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
<summary>实验记录器</summary>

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
<summary>路径、显示与自定义组件</summary>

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
<summary>Hydra 与超参数搜索</summary>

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
<summary>命令行选项</summary>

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

</details>

## Citation

```bibtex
@software{zan2026pytorchhydra,
  author  = {Zan, Zhuheng},
  title   = {{PyTorch Hydra Template}},
  year    = {2026},
  version = {0.9.0},
  url     = {https://github.com/jermmy19998/pytorch_hydra_template}
}
```

> **代码来源**：本仓库基于 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 改编，保留上游 [MIT 许可证和版权声明](LICENSE)。这是独立维护的原生 PyTorch 版本，版本号仅适用于本仓库，并非上游官方发布。
