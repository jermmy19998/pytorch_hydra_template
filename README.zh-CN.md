<h1 align="center">PyTorch Hydra Template For AI</h1>

<div align="center">

[English](README.md) | **简体中文**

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

基于原生 PyTorch 和 Hydra 的**图像分类模板**。训练和验证循环在 [engine.py](source/engine/engine.py)，不依赖 Lightning。

## 用 AI 完成新任务

1. 选择[中文提示词](prompt_CN.md)或[英文提示词](prompt_EN.md)，用相同语言描述数据格式、已有划分、交付物、验收条件和运行预算。可以直接发送任务说明，也可以自行创建 `TASK.zh-CN.md` 或 `TASK.md`。
2. 在编程助手中打开本仓库，提供必要的脱敏样本，请助手按所选提示词完成任务并逐项验证。
3. 对照验收条件检查代码差异、运行结果和未验证项。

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
uv pip install -e '.[dev]'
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

## 接入自己的分类数据

模型输入和输出格式兼容时，按需修改以下文件：

| 文件 | 修改位置 |
|---|---|
| [dataset.py](source/dataset/dataset.py) | 在 `FoldDataset.read()` 读取图像，`target()` 读取整数标签。 |
| [train.yaml](configs/train.yaml) | 在 `groups.loss` 和 `groups.metric` 下为需要的损失和 TorchMetrics 指标设置 `_target_`。 |
| [oof.py](source/engine/oof.py) | 按验证清单顺序保存折外预测，检查重复、缺失样本并合并各折。 |
| [engine.py](source/engine/engine.py) | 训练和验证共用 `forward_batch()`，推理也复用 `model_output()` 和 `predictions_from_logits()`。 |

自定义 `data.dataset._target_` 接收以样本 ID 为键、保持 CSV 顺序的映射 `rows` 和 `transform`，推理时还会传入 `predict=True`。验证集和推理集须保持清单顺序。目录推理支持灰度和 RGB 图片。

训练、验证和 OOF 共用同一组指标配置，分别累计。训练中的验证受 `trainer.limit_val_batches` 和 `trainer.overfit_batches` 控制。OOF 在每折训练结束后覆盖整个验证折，设置 `oof=false` 仍会正常验证。默认按样本数加权计算损失。下面的命令保留准确率，增加宏平均 F1，并按 F1 选择最佳权重。

```bash
python source/train.py fold=1 '+metric.metrics.f1={_target_:torchmetrics.classification.MulticlassF1Score,num_classes:10,average:macro}' metric.monitor=val/f1
```

## 数据与训练

在 [train.yaml](configs/train.yaml) 中设置超参数和增强，在 `groups` 下编辑模型、训练器、优化器、调度器、损失、指标和回调，用 `defaults` 选择各组的默认项。[base.yaml](configs/base.yaml) 保留数据、路径、运行选项、日志和实验预设。推理参数放在 [inference.yaml](configs/inference.yaml)。[configs/__init__.py](configs/__init__.py) 负责注册预设并统一设置 Hydra 输出目录和日志。命令行覆盖只对本次运行生效。

`python source/train.py` 默认使用 Hydra 注册的 `train_job`，只加载选中的预设。在 Python 中使用 `hydra.compose(config_name="train_job")` 获取相同的配置。

Hydra 直接调用 `timm.create_model`，通过 `model.model_name=resnet18` 切换网络。默认使用单通道，不下载预训练权重。旧全连接模型使用 `model=dense`。推理和导出需要匹配训练时的模型配置，导出也可指定 `config=/path/to/resolved.yaml`。

**已有分折表就直接传 `data.fold_csv=路径`**，训练不会重新分折。新划分从 1 开始，已有的 `0`、`03`、`valid` 等编号原样保留。固定划分为 `train` 和 `valid` 时，只跑 `fold=valid`。

文件路径相对于 CSV。省略 `sample_id` 时默认使用 `filepath`，同一文件的多个切片需各自指定唯一 ID。

```bash
python source/train.py data.fold_csv=data/demo/fold.csv fold=all lr=0.001 epochs=10 batch_size=128
```

<details>
<summary>CSV 示例与分折命令</summary>

MNIST 只需 `sample_id,fold`。自有图像的 `target` 从 0 开始，训练时设置 `num_classes`，并让模型输入尺寸匹配图像。

**生成 `fold.csv`**：`gen_fold.py` 默认在输入 CSV 同目录新建 `fold.csv`，不改原文件。保留原表的列名、顺序、值和相对路径，只在末尾追加 `fold`，新折号从 `1` 到 `num_folds`。例如 `train.csv` 的原表头为 `id,image,label`，输出示意如下：

```csv
id,image,label,fold
001,images/a.png,0,1
002,images/b.png,1,2
```

列名映射只用于读取，因此训练时也要传同样的映射。`group` 保持关联样本同折，`kfold` 随机划分，`keep` 沿用已有折号。只有显式指定 `overwrite=true` 才能替换已有输出。

```bash
python source/gen_fold.py input=data/train.csv columns.sample_id=id columns.filepath=image columns.target=label num_folds=5
python source/train.py data.fold_csv=data/fold.csv data.columns.sample_id=id data.columns.filepath=image data.columns.target=label num_classes=2 fold=all
```

</details>

<details>
<summary>多卡训练、学习率调度与实验记录</summary>

每张可见 GPU 同时只训练一折，按指定顺序轮流分配。两卡五折时，GPU 0 依次训练第 1、3、5 折，GPU 1 依次训练第 2、4 折。每折独立使用完整的 batch size，单独保存权重。

Hugging Face Accelerate DDP 让多张 GPU 共同训练同一折，多折按顺序进行。全局 batch size 需能被 GPU 数整除。主进程负责验证、保存权重和 OOF。用 `trainer.precision` 设置混合精度。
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
<summary>2.5D 切片与 3D 体数据</summary>

切片分类时，同一 `volume_id` 必须在同一折，并提供 `slice_id` 和 `volume_target`。原生 3D 分类按 `[D,H,W]` 整卷读取，每卷一行。NIfTI 需要安装 `.[volumes]`。

```bash
python source/train.py data.fold_csv=data/slices.csv data.input_type=2.5d model.in_chans=3 num_classes=2 aggregation=mean metric=volume_acc
python source/train.py data.fold_csv=data/volumes.csv model=volume data.input_type=3d 'data.image_size=[32,64,64]'
```

</details>

## 推理与错误分析

推理默认使用 MNIST 测试集。自有图片可传 `input_dir` 或 `input_csv`，模型和 `num_classes` 保持与训练一致。使用 `cv_dir` 时，推理从 `checkpoints.json` 选择权重，无需先生成 OOF。

FiftyOne 默认按置信度从高到低展示错分样本。`mode=all` 查看全部样本，`launch=false` 仅打印指标和前 10 个样本 ID，`level=volume` 用中间切片展示整卷分类结果。

```bash
python source/inference.py cv_dir="$run" output_file="$run/predictions.csv"
python -m pip install -e '.[fiftyone]'
python source/analyze.py cv_dir="$run"
python source/analyze.py cv_dir="$run" fold=1 launch=false
```

<details>
<summary>多折集成推理</summary>

```bash
python source/inference.py cv_dir=logs/cv 'folds=[1,3]' input_dir=images
python source/inference.py cv_dir=logs/cv input_csv=data/unseen.csv num_classes=2
```

</details>

<details>
<summary>续训、快照复现与导出</summary>

续训使用完整的 `last.ckpt` 和原划分，`epochs` 是目标总轮数。`run.json` 记录权重和本地源码快照的位置。只解压可信快照，原数据、环境和权重需另行保留。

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

## 帮助与参数

```bash
python source/train.py --help
python source/train.py --cfg job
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
<summary>实验与交叉验证</summary>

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
<summary>数据集与模型</summary>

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
<summary>设备、精度与训练控制</summary>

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
  metric.monitor            val/acc | val/loss | custom val/<key>
                            val/volume_acc | val/volume_auc | val/volume_loss
  metric.mode               max (accuracy) | min (loss)
  metric.metrics.acc.average  micro (sample accuracy)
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
```

</details>

<details>
<summary>路径、显示与自定义组件</summary>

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
<summary>Hydra 与超参数搜索</summary>

```text
  hydra.run.dir              output directory (logs/<run_id>)
  hydra.sweep.dir            sweep directory (logs/sweep_<timestamp>)
  hydra.sweep.subdir         trial directory template (job number and run ID)
  hydra.job_logging.root.level  DEBUG | INFO (default) | WARNING | ERROR | CRITICAL
  hydra.job_logging.handlers.file.filename  log path (output_dir/<task_name>.log)
```

</details>

<details>
<summary>命令行选项</summary>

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

> **代码来源**：本仓库基于 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 改编，保留上游 [MIT 许可证和版权声明](LICENSE)。这是独立维护的原生 PyTorch 版本，版本号仅适用于本仓库，并非上游官方发布。
