<h1 align="center">PyTorch Hydra Template · v0.7.0</h1>

<div align="center">

[English](README.md) | **简体中文**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Hydra](https://img.shields.io/badge/Config-Hydra_1.3-89B8CD)](https://hydra.cc/)
[![DDP](https://img.shields.io/badge/DDP-torchrun-EE4C2C)](source/engine/distributed.py)
[![Ruff](https://img.shields.io/badge/Code_style-Ruff-261230?logo=ruff)](https://docs.astral.sh/ruff/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit)](.pre-commit-config.yaml)
<br>

<a href="configs/logger/wandb.yaml"><img src="docs/assets/wandb.svg" height="36" alt="Weights &amp; Biases"></a>&nbsp;&nbsp;
<a href="configs/logger/swanlab.yaml"><img src="docs/assets/swanlab.svg" height="36" alt="SwanLab"></a>&nbsp;&nbsp;
<a href="configs/analyze.yaml"><img src="docs/assets/fiftyone.png" height="36" alt="FiftyOne"></a>

[![Tests](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/test.yml)
[![Code quality](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/code-quality-main.yaml/badge.svg?branch=main)](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/code-quality-main.yaml)
[![Coverage](https://codecov.io/gh/jermmy19998/pytorch_hydra_template/branch/main/graph/badge.svg)](https://codecov.io/gh/jermmy19998/pytorch_hydra_template)
[![MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/jermmy19998/pytorch_hydra_template/pulls)
[![Contributors](https://img.shields.io/github/contributors/jermmy19998/pytorch_hydra_template)](https://github.com/jermmy19998/pytorch_hydra_template/graphs/contributors)

</div>

用原生 PyTorch 和 Hydra 搭建深度学习项目，支持单卡训练、分布式训练和交叉验证。🚀

[直接使用已有 CSV 分折](#csv-分折与整卷分析)，也可以一次生成后重复使用。支持 2D 图片、相邻切片（2.5D）和原生 3D 体数据，训练后可按样本或整卷查看折外预测（OOF）。

> **代码来源**：本仓库基于 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 改编，保留上游 [MIT 许可证和版权声明](LICENSE)。这是独立维护的原生 PyTorch 版本，版本号仅适用于本仓库，并非上游官方发布。

## 与上游的区别

本版沿用上游的 Hydra 配置分组、训练与推理入口以及 MNIST 示例，把 Lightning 的训练控制逻辑改为可直接阅读和修改的 [PyTorch 训练引擎](source/engine)。如果你想调整反向传播、指标汇总或检查点策略，可以从 [engine.py](source/engine/engine.py) 和 [callbacks.py](source/engine/callbacks.py) 开始。

这是一个 MNIST 分类示例。Hydra 组合 YAML 并创建对象；训练、反向传播、验证、日志、分布式通信和权重恢复由项目代码显式执行。不需要安装 Lightning、Fabric、TorchMetrics 或 lightning-utilities。

## 运行

```bash
git clone https://github.com/jermmy19998/pytorch_hydra_template.git
cd pytorch_hydra_template
```

在仓库根目录使用 Linux Bash，以下环境**二选一**。两种方式都会通过 `requirements.txt` 安装项目及 `dev`、`search` 依赖。

每组最后一条命令用于安装 SwanLab 实验跟踪和 FiftyOne 可视化依赖。只用 CSV 训练和离线错误报告（`launch=false`）时可以跳过。

### uv

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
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

### 验证安装

```bash
python -m pip check
python source/train.py --help
python source/train.py debug=fdr data.fold_csv=null
python source/train.py data.fold_csv=null trainer.max_epochs=1 logger=csv seed=0
```

依赖和命令入口定义在 `pyproject.toml`。移动项目目录后需重新安装可编辑包。安装后可在仓库外运行 `train_command`、`inference_command` 和 `analyze_command`。

`data.fold_csv=null` 会忽略本地分折表。首次运行会下载 MNIST 至 `data/`。默认 CPU 训练 10 轮，全局批量 128，Adam 学习率 0.001。官方训练集划分为 55,000 张训练、5,000 张验证，官方 10,000 张测试图像保持独立。仅在复现旧实验时使用 `data.split=legacy` 合并重划。读取 NIfTI 文件需安装 `python -m pip install -e ".[volumes]"`，NPY 无需额外依赖。

## v0.7.0 训练选项

默认 `task=classification`。`task=regression` 使用单输出、MSE 损失和 MAE 指标，示例把数字标签当数值目标。更换数据时修改 [dataset.py](source/dataset/dataset.py)，加载与采样在 [loader.py](source/dataset/loader.py)。分类使用分层折，回归使用打乱后的普通折。

两种调度器都使用 timm。Plateau 按轮更新，Cosine 还可按实际优化步更新。梯度按累积窗口内的样本数加权，最后不足一组也会更新。EMA 在每次有效更新后执行，SWA 按轮平均并用训练数据重新估计 BatchNorm 统计量，两者二选一。验证、最佳权重、OOF 和推理使用相同的选定权重，完整检查点另存原始模型和平均状态。`trainer.check_finite=true` 检查损失、梯度和指标。`strict_resume=true` 校验已记录的关键配置、数据指纹和进程数；余弦续训时保持 `scheduler.T_max` 一致。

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

## 命令行帮助

`python source/train.py --help` 列出训练入口的内置参数、可选值、默认值和范围。用 `--cfg job` 查看覆盖参数后实际生效的配置。

```bash
python source/train.py --help
python source/inference.py --help
python source/analyze.py --help
python source/train.py --cfg job trainer=ddp logger=swanlab
python source/train.py --hydra-help
torchrun --help
```

`--cfg job` 只打印合并后的任务配置，适合在训练前检查参数。`--hydra-help` 查看 Hydra 的参数，`torchrun --help` 查看进程启动选项。

### 训练参数完整速查

展开各组可查看与 `train.py --help` 一致的全部内置参数。`|` 表示可选值，`bool` 表示 `true` 或 `false`，括号内标明默认值或用途。内置训练参数直接使用 `key=value`；切换预设后默认值可能改变。自定义组件的额外参数由对应构造函数决定。

<details>
<summary>配置预设</summary>

```text
  task                  classification (default) | regression (scalar)
  data                  mnist (default)
  model                 mnist (default) | volume (3D)
  trainer               default | cpu | gpu | mps | ddp (CUDA) | ddp_sim (CPU DDP)
  optimizer             adam (default) | adamw
  scheduler             plateau (default) | cosine; use '~scheduler' to disable
  loss                  cross_entropy (classification) | mse (regression default) | mae
  metric                accuracy (classification) | loss | mae (regression default) | rmse
                        volume_acc | volume_auc (binary) | volume_loss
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
  train                 bool (true); false evaluates ckpt_path without training
  ema                   bool (false); average after every optimizer update
  ema_decay             number in [0,1) (0.999)
  swa                   bool (false); average at epoch end; mutually exclusive with ema
  swa_start             first SWA epoch (1, one-based)
  strict_resume         bool (true); check settings, world size and data fingerprint
  output_policy         error (default) | overwrite; use a fresh directory for resume
  ckpt_path             null (default) | checkpoint path; resume/evaluate one split only
  seed                  integer (42) | null to skip global seeding
  tags                  string list ([dev]); e.g. 'tags=[baseline,aug]'
  task_name             string (train); controls the log filename
  run_id                string (generated from time, model, metric, seed, LR and batch size)
  fold                  1 | 1,3 | A,B | all; default all with CSV, standard otherwise
                        CSV IDs are used as written; legacy MNIST without CSV uses 0..K-1
  data.folds            null (default) | all | list, e.g. 'data.folds=[1,3]'
  data.fold             null (default) | one ID; legacy layout without fold_N/
                        Choose only one of fold, data.fold and data.folds.
  data.num_folds        integer >= 2 (5); only for legacy MNIST without CSV
  data.fold_seed        integer (42); keep fixed across folds
  aggregation           none (default) | mean | max | topk_mean | weighted_mean | vote
  top_k                 positive integer (5); topk_mean uses up to this many slices
  parallel              bool (false); one fold per visible GPU, no torchrun or DDP
  oof                   null (auto: on only for fold training) | true | false
                        Requires fold training when true. Does not toggle epoch validation.
                        Fast dev runs skip OOF. No separate test switch.
```

</details>

<details>
<summary>数据集与模型</summary>

```text
  data.data_dir              directory (paths.data_dir)
  data.fold_csv              auto (data_dir/fold.csv) | CSV path | null (legacy MNIST)
  data.image_root            path for relative images (default: CSV directory)
  data.input_type            2d (default) | rgb | 2.5d | 3d
  data.image_size            28 (default) | positive integer | null (native) | [D,H,W] (3d)
  CSV column overrides       null (canonical name) or original header for each key:
                             data.columns.sample_id, data.columns.filepath, data.columns.fold,
                             data.columns.target, data.columns.group_id, data.columns.volume_id,
                             data.columns.slice_id, data.columns.volume_target, data.columns.weight,
                             data.columns.mask_path, data.columns.prediction_path
  data.batch_size            positive global integer (128), divisible by world size
  data.train_val_test_split  three counts ([55000,5000,10000]); standard split only
  data.split                 official (default) | legacy (pool train and test)
  data.task                  inherits task; stratified classification or shuffled regression
  data.split_seed            integer (42); standard split only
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
  trainer.limit_test_batches     positive batch count | fraction in (0,1] (1.0)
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
  metric.monitor            val/acc | val/loss | val/mae | val/rmse | custom val/<key>
                            val/volume_acc | val/volume_auc | val/volume_loss
  metric.mode               max (accuracy) | min (loss, mae, rmse)
  metric.meter.task         inherits task with metric=loss
  metric.meter._partial_    true (required for the device-aware meter factory)
  optimized_metric        logged scalar key (unset; Optuna uses the best monitored value)
  Legacy aliases: model.optimizer.*, model.scheduler.*, model.compile map to
  optimizer.*, scheduler.*, trainer.compile respectively.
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
  extras.enforce_tags        bool (true)
  extras.print_config        bool (true)
  data._target_, model._target_, model.net._target_, optimizer._target_,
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

## 查找和复现实验

默认目录名包含时间、模型和指标的**配置名**、种子、学习率与批大小。`logger=csv,swanlab` 不用引号，同时写入 CSV 和 SwanLab。使用 `-m` 时逗号仍表示 Hydra 扫参。SwanLab 默认离线，实验名与运行名一致，多折时附加折号。`logger.swanlab.name` 只覆盖显示名。

```bash
python -m pip install -e ".[swanlab]"
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
python source/train.py trainer.max_epochs=1 logger=csv,swanlab seed=42 trainer.deterministic=true
```

训练默认 `seed=42`，可用 `seed=null` 关闭。普通划分 `data.split_seed`、交叉验证划分 `data.fold_seed` 独立设置，默认都是 42。`trainer.deterministic=true` 强制使用确定性算法并关闭 cuDNN benchmark；不支持的操作可能报错，训练也可能变慢。环境变量应在启动 Python 前设置。

每次实验请使用新目录。每次保存权重时，运行目录或各折目录下的 `run.json` 会记录最佳权重、最后一轮权重和 `repro/<snapshot_id>.zip` 路径。原生检查点的 `run`、CSV 超参数和 SwanLab 配置中都有同一个快照 ID。正常训练（不含 `fast_dev_run`）会保存当时的 `source/**/*.py`、YAML 配置（排除 `configs/local`）、解析后的配置、依赖版本、运行环境和文件哈希。快照在训练时直接读取本地磁盘上的文件，包括已保存的修改和新增的源码文件，不依赖 Git 或 GitHub。解析后的配置可能含敏感信息，请勿直接公开快照。

替换下面的 `YOUR_RUN_ID`，多折时再追加 `/fold_1` 等折目录。只解压可信快照，使用相同环境与原始数据。重建环境时对照 `requirements.lock` 和 `manifest.json`。复现默认只写 CSV，结果保存到新目录。

```bash
run=logs/YOUR_RUN_ID
cat "$run/run.json"
archive=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_path"])' "$run/run.json")
work=$(mktemp -d)
python -m zipfile -e "$archive" "$work"
cd "$work"
cat manifest.json
python source/train.py --config-name replay
```

DDP 请使用原来的 `torchrun` 进程数。数据移动后覆盖 `data.data_dir`；续训实验还需保留起始权重，必要时覆盖 `ckpt_path`。复现会检查进程数、起始权重哈希及 MNIST 数据和划分哈希。自定义数据集需实现 `fingerprint()`。快照不包含数据集、外部代码和权重，请单独备份。更换设备、软件环境或不设种子时，不保证逐位一致。旧实验无法自动补回历史源码。

## 导出权重和部署模型

训练默认保存完整 `.ckpt`，只有完整检查点能续训。`.pt` 和 `.pth` 导出纯参数字典，`.torchscript` 用于兼容已有部署，`.onnx` 导出支持动态批大小的推理图。导出器会用批大小 1 和 2 对比 ONNX 与 PyTorch 输出。输入为单个浮点张量，输出为原始 logits，预处理在模型外完成。只有 ONNX 需要额外安装依赖。

```bash
python -m pip install -e ".[onnx]"
python source/export.py --help
ckpt=logs/YOUR_RUN_ID/checkpoints/last.ckpt
python source/export.py "$ckpt" model.pt
python source/export.py "$ckpt" model.pth
python source/export.py "$ckpt" model.torchscript
python source/export.py "$ckpt" model.onnx --shape 1 28 28
```

需要最佳模型时，把 `last.ckpt` 换成 `run.json` 中的 `best_model_path`。默认架构为 MNIST。模型改过时，请在快照解压目录中运行当时的 `source/export.py`，附加 `--config resolved.yaml`，并使用权重绝对路径。`--shape` 不包含批大小。导出器拒绝覆盖已有文件。安装后的快捷命令是 `export_command`。

## SwanLab 实验记录

在仓库根目录安装可选依赖。以下命令使用[默认离线配置](configs/logger/swanlab.yaml)，无需登录，不上传数据：

```bash
python -m pip install -e ".[swanlab]"
python source/train.py logger=swanlab logger.swanlab.project=mnist logger.swanlab.name=baseline trainer.max_epochs=1
```

每次运行的 `swanlog/` 目录保存超参数和指标，默认位置为 `logs/<run_id>/swanlog/`。DDP 只在全局 rank 0 创建一个实验。`debug=fdr` 会禁用日志，检查 SwanLab 请用上面的单轮训练命令。若要同步到云端，请先登录并显式选择在线模式：

```bash
swanlab login
python source/train.py logger=swanlab logger.swanlab.mode=online
```

## 直接使用单轮训练和验证函数

下面用两组独立的模拟数据在 CPU 上跑一轮训练和验证，直接调用 [engine.py](source/engine/engine.py)，不需要 Hydra 或下载数据。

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

默认情况下，两个函数都返回 `{"loss": ..., "acc": ...}`。`valid_one_epoch` 不更新参数，测试也复用它。默认按分类任务处理 `(images, targets)`，损失函数应返回批次均值。

[train.py](source/train.py) 中的 `main()` 负责命令行启动，`train(cfg)` 负责 epoch 循环、验证和早停。[oof.py](source/utils/oof.py) 中的 `with_folds` 按配置调度各折并汇总结果。DDP 下，同一次实验的各折共用进程组，每折重新创建模型和优化器。同一入口处理验证和测试的批次限制、精度与计时。[engine.py](source/engine/engine.py) 中的两个单轮函数共用 `_forward_batch` 完成数据迁移、前向传播、损失计算和指标更新，只有 `train_one_epoch` 做反向传播并更新参数。

[builders.py](source/utils/builders.py) 负责初始化模型、数据和 DDP；[precision.py](source/utils/precision.py) 选择混合精度类型；[utils.py](source/utils/utils.py) 管理批次数和进度显示；[metrics.py](source/engine/metrics.py) 汇总跨进程指标；[checkpoint.py](source/engine/checkpoint.py) 保存和恢复训练状态。

`trainer` 只是 Hydra 配置组，不再对应 Python 对象。命令行仍可使用 `trainer=ddp`。调用 `metrics, objects = train(cfg)` 后，多折结果从 `objects["folds"][fold]` 读取；普通训练和单折训练可直接读取 `objects["optimizer"]`、`objects["scheduler"]`、`objects["epoch"]`（从 0 开始）和 `objects["global_step"]`。

## 常用命令

以下示例假设已激活环境。Hydra 用 `+` 添加配置中没有的字段，用 `++` 添加或覆盖。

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

GPU 需安装匹配的 CUDA 版 PyTorch 和 torchvision。分布式任务由 `torchrun` 创建进程，不再由训练脚本自行拉起子进程。CPU 使用 Gloo，CUDA 优先使用 NCCL。全局 batch size 必须能被进程数整除。`debug=fdr` 只跑各阶段一个批次，不写检查点或实验日志；`debug=profiler` 报告各阶段耗时。

### 在 Linux 中使用 torchrun

```bash
source .venv/bin/activate
# Check the configuration with one batch on two CPU processes
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp_sim debug=fdr
# Train on two GPUs and save logs
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp logger=csv hydra.run.dir=logs/ddp
# Evaluate on two GPUs
torchrun --standalone --nproc-per-node=2 source/train.py train=false trainer=ddp ckpt_path=logs/ddp/checkpoints/last.ckpt
```

`trainer=ddp` 和 `trainer=ddp_sim` 默认 `devices: auto`，用 `--nproc-per-node` 控制本机进程数。若环境没有 `torchrun` 命令，使用 `python -m torch.distributed.run` 替代。单进程仍使用 `python source/train.py`。不要同时启动多个 Hydra 入口。

`LOCAL_RANK` 绑定本机 GPU，`RANK` 和 `WORLD_SIZE` 决定数据分片和全局指标汇总。只有全局 rank 0 运行 Hydra、写日志与检查点；其他进程接收同一份已解析的任务配置。顺序执行 `-m` 扫描时，每次实验独立创建并释放进程组。跨节点运行需要各节点能访问相同的代码、数据和检查点路径；当前仅验证了单机 CPU 双进程。

## CSV 分折与整卷分析

已有划分直接传 `data.fold_csv`，不会重新分折。默认自动读取 `data/fold.csv`，省略 `fold` 时运行 CSV 全部折。可用 0、1、不连续整数、保留前导零的编号或简单英文名称，各折大小可以不同。每行只属于一个验证折，其余折用于训练，不要把独立测试集混入。`gen_fold.py` 是可选工具，默认输出 `data/fold.csv`，从 1 开始，`--start 0` 可改编号；不会自动覆盖已有文件。仅在没有 CSV 时保留原有 MNIST 示例：不选折用普通划分，指定折时按旧的 0 起始编号生成运行目录内的 CSV。

**用 CPU 跑通一折。** 示例把分折表放在独立目录，不会改变默认自动读取的文件。每次运行使用新的实验目录。

```bash
test -f data/mnist_cv/fold.csv || python source/gen_fold.py --num-folds 5 --output data/mnist_cv/fold.csv
mkdir -p logs
run_dir=$(mktemp -d logs/mnist_demo.XXXXXXXX)
python source/train.py data.fold_csv=data/mnist_cv/fold.csv fold=1 trainer.accelerator=cpu trainer.max_epochs=1 logger=csv oof=true hydra.run.dir=$run_dir
python source/analyze.py mode=errors cv_dir=$run_dir/fold_1 launch=false
```

运行目录下的 `fold.csv` 固定本次划分，`evaluation.json` 记录评估设置。权重在 `fold_1/checkpoints/`。`oof.csv` 只包含实际运行的验证折，启用整卷聚合后还会生成 `oof_volume.csv`。

```bash
# Existing folds: no generation or re-splitting
python source/train.py data.fold_csv=data/fold.csv fold=all
python source/train.py data.fold_csv=data/custom.csv data.columns.filepath=image data.columns.fold=cv data.columns.target=label fold=A,B

# Optional generation: choose one source and a fresh destination
python source/gen_fold.py --help
python source/gen_fold.py --num-folds 5
python source/gen_fold.py --images data/classes --output data/classes.csv
python source/gen_fold.py --input images.csv --strategy group --num-folds 4 --output data/groups.csv
python source/gen_fold.py --input existing.csv --strategy keep --column fold=cv --column filepath=image --output data/imported.csv
```

普通图像最少提供 `filepath,fold,target`，省略 `sample_id` 时用路径作唯一 ID。路径默认相对 CSV；MNIST 内置数据只需 `sample_id,fold`。多切片任务示例：

```csv
sample_id,filepath,fold,group_id,volume_id,slice_id,target,volume_target
S01,a/00.png,1,P1,V1,0,0,1
S02,a/01.png,1,P1,V1,1,1,1
S03,b/00.png,3,P2,V2,0,0,0
S04,b/01.png,3,P2,V2,1,0,0
```

`volume_id` 必须全局唯一，`slice_id` 按数值排序，`group_id` 可选。没有真实切片标签时整列省略 `target`，使用 `volume_target` 做弱监督并选择整卷指标；这不等价于有切片标注或多实例学习，不输出切片准确率。二分类 `max` 和 `topk_mean` 聚合正类概率，多分类逐类取值再归一化；`weighted_mean` 读取 `weight`。`volume_auc` 要求验证折同时含两个类别。`oof.csv` 保留逐样本结果，`oof_volume.csv` 保存整卷结果。推理的 `input_csv` 是新样本，不能用训练集的集成预测代替 OOF。运行目录与快照包含 CSV，可能含私有路径和标识，请妥善保管。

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

原生 3D 每行一个样本，使用 `sample_id,filepath,fold,target`，支持 `[D,H,W]` 的 `.npy` 和可选 NIfTI。默认整卷缩放到 28³，`null` 保持原尺寸，同批形状须一致。2.5D 取同卷前、中、后三张，边界复制。FiftyOne 用预览图筛选；可打开报告目录的 `index.html`；`samples.csv` 的 `viewer` 指向本地 HTML，可滚动查看切片、正交中心图与切片概率曲线（如有）。预览不用于定量测量。

分割分析读取已有 `mask_path,prediction_path` 离散掩码，不训练分割网络。多类设置 `mask_class`。整卷按连续切片重建或读取 3D 掩码，原始网格须对齐。HD95 为双向表面距离合并的第 95 百分位，Surface Dice 按表面体素计数，不按面积加权。`spacing` 顺序为 D,H,W 或 H,W，默认用 NIfTI 体素大小，其他格式默认单位间隔。双方空掩码 Dice=1、HD95=0，单方为空 HD95 未定义，单独计数。

### 训练命令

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

# Evaluate one fold
python source/train.py train=false fold=1 ckpt_path=logs/cv/fold_1/checkpoints/last.ckpt
```

`fold=1,3` 等价于 `'data.folds=[1,3]'`，不需要引号、方括号或 `-m`。`fold=all` 读取 CSV 内所有折号。不指定 `parallel=true` 时各折依次执行，默认设备是 CPU，单卡请加 `trainer=gpu`。

终端进度条原地刷新，每轮结束保留一行摘要。加上 `callbacks.rich_progress_bar.live=false` 可关闭动态进度条，保留摘要。终端轮次从 1 开始，CSV 和权重文件里的轮次仍从 0 开始。

`parallel=true` 自动使用可见的 CUDA GPU，每张卡同时只训练一折，空闲后领取下一折。只有一张卡时依次执行。每折独立使用完整的 `data.batch_size`，模型、优化器、日志和权重各自独立，输出到 `fold_<折号>/`。不要与 `torchrun` 或 `trainer=ddp` 混用；DDP 是多卡共同训练同一折。

旧写法 `data.fold=2` 直接写入运行目录，不能与 `fold` 或 `data.folds` 同时使用。续训时一次只恢复一折，保持划分参数一致。折训练默认开启 `oof=true`，不逐折评估独立测试集。`oof=false` 跳过额外的整折预测和 OOF/CV 文件生成，不影响每轮验证。如需单独评估该折的独立测试集，使用 `train=false fold=1 ckpt_path=...`，折号须与权重一致。不分折的普通训练仍默认评估测试集。

[OOF](source/utils/oof.py) 在主进程上使用选中的最佳权重重新预测该折完整验证集，没有保存最佳权重时用最后的模型，`fast_dev_run` 跳过。合并的 `oof.csv` 包含原始训练样本编号、折号、标签、预测类别和各类概率。`cv_results.csv` 记录各折准确率和权重路径，`cv_summary.json` 记录折均值、总体标准差、按样本计算的整体准确率和覆盖情况。只跑部分折会标记 `complete: false`。重复实验请换输出目录。

## FiftyOne 样本分析

[分析入口](source/analyze.py) 独立于训练。默认在本机 5151 端口启动临时 FiftyOne 数据集。只需报告时追加 `launch=false`，常规 CSV 分析和 PCA 无需安装 FiftyOne。安装后的命令为 `analyze_command`。请将示例目录替换为实际实验目录。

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
python source/analyze.py mode=leakage data.num_folds=5 data.fold_seed=42
python source/analyze.py mode=leakage manifest=images.csv launch=false
python source/analyze.py mode=duplicates ckpt_path=logs/cv/fold_1/checkpoints/last.ckpt similarity=0.995
python source/analyze.py mode=embeddings ckpt_path=logs/cv/fold_1/checkpoints/last.ckpt method=umap
```

默认输出到 `logs/analyze_<timestamp>/`：`samples.csv` 保存筛选后的样本和可用的各折快照 ID，`summary.json` 保存数量、完整输入集的准确率与混淆矩阵（行是真实类别，列是预测类别）。没有匹配样本时不会启动界面。分析不会修改原始标签。

- `oof` 支持交叉验证根目录或单折目录中的 `oof.csv`。`errors` 按错误预测置信度排序，`mistakes` 按 `1 - P(target)` 排查疑似错标，`hardness` 按预测熵筛选困难样本。排序只供人工复核，不代表标签一定错误。
- `compare` 仅展示模型预测不一致的样本，要求样本 ID、标签、折号、类别数和已有的数据指纹一致。界面中的 `pred_1`、`pred_2` 等按命令输入顺序排列。
- 优先读取运行目录内冻结的 CSV；旧版 MNIST 实验使用官方训练集，在 `data/analysis_cache` 缓存原图。自定义图片传入 `manifest=images.csv`，使用唯一的字符串或整数 ID 和非负整数类别编号，路径相对 CSV 文件。泄漏检查必须提供 `fold`，可选 `group_id` 用于检查同一主体跨折。

```csv
sample_id,filepath,target,fold,group_id
0,images/a.png,1,0,subject_01
1,images/b.png,0,1,subject_02
```

- `duplicates` 检查 RGB 像素完全相同的图片，`leakage` 检查跨折重复图片和主体。MNIST 要指定与训练时一致的折数和划分种子。可选 `similarity` 配合一个固定权重，按余弦相似度检查最近邻，耗时随样本数平方增长，候选结果需人工核实。
- `embeddings` 将样本 ID、特征、二维坐标写入 `features.npz`，支持 `method=pca`、`tsne` 或 `umap`。[特征提取](source/analysis/embeddings.py) 使用 `CSVImages` 预处理并取最后一个线性层的输入。更换任务时应适配预处理、特征层和模型配置。

## 迁移到新任务

模型只负责前向传播。替换 `source/dataset/`、`source/models/` 和对应的 Hydra 配置后，按需修改下列文件：

| 文件 | 职责 | 配置 |
|---|---|---|
| [optimizer.py](source/engine/optimizer.py) | 可训练参数、参数分组和优化器 | `configs/optimizer/` |
| [manifest.py](source/dataset/components/manifest.py) | 读取样本 ID、分折和分组信息 | `data.columns` |
| [images.py](source/dataset/components/images.py) | 加载 2D、2.5D 和 3D 输入 | `data.input_type`, `data.image_size` |
| [aggregation.py](source/engine/aggregation.py) | 按整卷聚合分类概率 | `aggregation`, `top_k` |
| [scheduler.py](source/engine/scheduler.py) | 学习率策略与更新时机 | `configs/scheduler/` |
| [loss.py](source/engine/loss.py) | 创建损失函数并移到目标设备 | `configs/loss/` |
| [metrics.py](source/engine/metrics.py) | 根据模型输出和标签累计指标，按需跨进程汇总 | `configs/metric/` |
| [engine.py](source/engine/engine.py) | 批次处理、训练、验证和预测转换 | `configs/trainer/` |

`metric=accuracy` 默认最大化 `val/acc`，`metric=loss` 改为最小化 `val/loss`。最佳分数、默认早停、检查点选择和交叉验证汇总跟随 `metric.monitor` 与 `metric.mode`。CSV 按实际返回的指标自动扩展列。`scheduler=plateau` 独立监控 `scheduler.monitor`，默认是 `val/loss`。删除调度器可用 `~scheduler`。

```bash
python source/train.py optimizer=adamw optimizer.lr=0.0003 scheduler=cosine metric=loss loss.label_smoothing=0.1
python source/train.py fold=1,3 oof=true metric=loss logger=csv seed=42
```

OOF 在主进程加载最佳权重后直接调用 `valid_one_epoch(..., return_predictions=True, sync_dist=False)`，返回指标、预测和标签。它使用完整、未分片的验证折，不受调试批次数限制；`fast_dev_run` 不生成 OOF。普通验证和测试只返回指标。自定义指标实现 `update(loss, logits, targets)` 和 `compute(sync_dist=True)`；`sync_dist=False` 时不得执行跨进程同步。`cv/mean` 是各折主指标的平均值，不代表合并样本后重新计算的 AUC 等非线性指标。

`predict_one_epoch` 和 OOF 共用 `predictions_from_logits`。分类输出 softmax 概率，单目标回归输出原始数值。FiftyOne 错误分析仍需分类概率。

## 单模型与多折集成推理

[inference.py](source/inference.py) 使用单进程。`cv_dir`、`ckpt_path`、`ckpt_paths` **三选一**。指定 `cv_dir` 时优先读取 `checkpoints.json`，关闭 OOF 也能推理，旧实验回退到 `cv_results.csv`，不会把同一折的最佳权重和最后一轮重复计入。模型结构要与训练时一致。分类集成平均各模型的 softmax 概率，回归集成平均原始预测值。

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

`cv_dir` 可指向整个实验或单折目录。新数据用 `input_csv` 指定，匹配训练时的模型和输入列，不要求提供折号。已保存的 `fold.csv` 记录训练划分，不是待预测数据。2.5D、3D 或整卷聚合需要 `input_csv`。`input_dir` 是独立的 MNIST 适配器，会转成 28×28 灰度图。两者均不传时，默认 MNIST 示例使用官方测试集。

```bash
python source/inference.py cv_dir=logs/volumes model=volume input_csv=data/unseen.csv output_file=logs/volumes/predictions.csv
```

## 保存、续训与测试

`train=false` 只加载已有权重计算测试指标，不创建优化器；必须提供 `ckpt_path`。需要导出预测概率时使用 `inference.py`。

默认输出在 `logs/<run_id>/`。`checkpoints/` 默认保留每个完整轮次。`best.ckpt` 旁的 `best.json` 记录从 0 开始的 `epoch`、终端显示的 `epoch_number`、步数、折号、监控指标、分数、验证损失及当次指标。分数相同时保留先前的最佳权重。`best.ckpt` 在验证改善时更新，轮中最佳仅保存权重。`last.ckpt` 在每轮结束时更新，即使该轮没有验证也可用于续训。`save_weights_only=true` 不支持完整续训。定期存档从 0 编号，例如每 5 轮保存的第一份是 `epoch_004.ckpt`。`keep_last_n` 只限制定期存档，不影响最优权重。续训建议另建目录，`output_policy=overwrite` 允许覆盖但不会清空历史文件。

```bash
python source/train.py trainer.max_epochs=1 hydra.run.dir=logs/example
python source/train.py train=false ckpt_path=logs/example/checkpoints/last.ckpt
python source/train.py ckpt_path=logs/example/checkpoints/last.ckpt trainer.max_epochs=3
```

`max_epochs` 是目标总轮数，不是追加轮数。评估和恢复时要使用相同的网络配置。原生完整检查点保存模型、优化器、调度器、梯度缩放器、轮数、全局步数、早停和最佳分数、数据模块及主进程随机状态。恢复粒度为 epoch，不支持在批次或时间间隔中间恢复。老版本文件若能用 `weights_only=True` 读取且键名匹配，可通过 `state_dict` 评估；不保证旧框架完整快照能直接续训。不要为未知来源的文件关闭安全加载。

`logger=csv` 在输出目录生成 `csv/metrics.csv` 和 `csv/hparams.yaml`。可选 `logger=tensorboard` 需要安装 `tensorboard`。W&B、MLflow、Aim、Comet 和旧版 Neptune 是按需导入的 SDK 适配器，需要相应软件包和服务支持；密钥由 SDK 从环境读取。没有启用远程日志时不连接这些服务。

## 原接口与本地实现

| 原项目使用的功能 | 本地实现 |
| --- | --- |
| `train` / `train=false`、设备迁移、自动优化、精度、梯度裁剪 | [engine.py](source/engine/engine.py) 的 `train_one_epoch`、`valid_one_epoch` 与 [train.py](source/train.py) |
| `LightningModule`、训练/验证/测试步骤、优化器 | [model.py](source/models/model.py) 的 `MNISTModule(nn.Module)`；前向传播返回 logits，单轮函数计算损失和准确率 |
| `LightningDataModule`、`save_hyperparameters` | [dataset.py](source/dataset/dataset.py) 的普通 Python 类和显式参数，保留 `prepare_data/setup/teardown` 与三个加载器 |
| `self.log`、`MeanMetric`、`Accuracy`、`MaxMetric` | `ClassificationMetrics` 用样本数加权，跨进程先汇总再相除，提供 `metrics` 和 `val/acc_best` |
| `ModelCheckpoint`、`EarlyStopping`、Rich 摘要与进度 | [callbacks.py](source/engine/callbacks.py)；早停按验证检查次数计数，Top-K 按验证指标保存 |
| 日志和超参数 | [loggers.py](source/engine/loggers.py)、[logging_utils.py](source/utils/logging_utils.py)；由 入口脚本通过 `ExitStack` 统一关闭 |
| `seed_everything`、DDP、主进程日志 | [seed.py](source/utils/seed.py)、[distributed.py](source/engine/distributed.py)、[pylogger.py](source/utils/pylogger.py) |

[模型组件](source/models/components/simple_dense_net.py) 定义网络层，[model.py](source/models/model.py) 只定义模型架构。[数据组件](source/dataset/components/transforms.py) 封装图像预处理，数据模块负责下载、划分与加载。

这里实现的是模板实际使用的训练流程，不是通用框架的完整兼容层。新增任务时先替换 `source/dataset` 和 `source/models`，再修改 `configs/data` 与 `configs/model`。配置中的 `_target_` 指向可导入的本地类或 PyTorch 对象。

## 验证

```bash
python -m pytest -q
python -m pytest -k "not slow"
ruff check .
ruff format --check .
```

测试包含数据划分、训练与仅测试权重时的指标一致性、恢复与连续训练参数比较、早停、Top-K、日志、双进程 CPU 和 Hydra/Optuna 多次运行。GPU、TensorBoard、W&B 用例根据环境启用。

迁移参考：[API 索引](https://lightning.ai/docs/pytorch/stable/optional-api/api)、[Trainer](https://lightning.ai/docs/pytorch/stable/common/trainer.html)、[模型](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html)、[数据](https://lightning.ai/docs/pytorch/stable/data/datamodule.html)、[检查点](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.ModelCheckpoint.html)、[早停](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.EarlyStopping.html)、[日志](https://lightning.ai/docs/pytorch/stable/extensions/logging.html)。

## Citation

如果你的研究使用了这个原生 PyTorch 模板，请引用实际使用的版本：

```bibtex
@software{zan2026pytorchhydra,
  author  = {Zan, Zhuheng},
  title   = {{PyTorch Hydra Template}},
  year    = {2026},
  version = {0.7.0},
  url     = {https://github.com/jermmy19998/pytorch_hydra_template}
}
```
