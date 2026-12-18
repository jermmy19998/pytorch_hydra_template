<h1 align="center">PyTorch Hydra Template For AI</h1>

<div align="center">

[English](README.md) | **简体中文**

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
python source/train.py data.fold_csv=data/demo/fold.csv fold=1 trainer.accelerator=cpu epochs=1 logger=csv hydra.run.dir="$run"
cat "$run/fold_1/checkpoints/best.json"
```

最佳权重默认保存在 `$run/fold_1/checkpoints/best.ckpt`，`best.json` 记录文件名、分数和轮次。所有选中折训练结束后，主进程依次读取每折的最佳权重，预测该折完整验证集。单折只读取本折。GrayAI 的 `OOF(summary=True)` 在 `compute()` 时显示各折样本数和总数，`save()` 将预测写入每折目录和运行目录的 `oof.csv`。

CSV 按选折顺序和折内清单顺序排列，列为 `id,fold,target,pred_0,pred_1,…`，其中 `pred_*` 是分类概率。只有体积标签时样本表省略 `target`，体积结果见 `oof_volume.csv`。数字折号保持不变，命名折从最大数字折号之后依次编号。`fold.csv` 保留原名，`analyze.py` 自动还原。关闭最佳权重保存时跳过 OOF，不使用 `last` 替代。

在 [callbacks.yaml](configs/callbacks/callbacks.yaml) 设置 `model_checkpoint.extension`，或在命令行传 `callbacks.model_checkpoint.extension=pt`。GrayAI 的 `SaveCheckpoint` 将 `.pt` 保存为原生 `state_dict`，`.ckpt` 保存模型（`model`）和训练组件，`.torchscript` 保存可用 `torch.jit.load` 加载的推理模型。推理和 OOF 只需要权重文件。

完整续训时请同时保留权重和对应的 `.resume` 文件，例如 `last.ckpt` 与 `last.ckpt.resume`。`ckpt_path` 仍指向权重文件。配套文件包含早停状态、随机数状态、数据指纹以及权重格式未包含的训练状态。`save_weights_only: true` 和轮内验证产生的权重不带续训文件。

## 接入自己的分类数据

模型输入和输出格式兼容时，按需修改以下文件：

| 文件 | 修改位置 |
|---|---|
| [dataset.py](source/dataset/dataset.py) | 在 `FoldDataset.read()` 读取图像，`target()` 读取整数标签。 |
| [train.yaml](configs/train.yaml) | 在 `defaults` 中选择 [损失](configs/loss) 和 [准确率](configs/metric/metric.yaml)。 |
| [GrayAI OOF](source/engine/engine.py) | 按验证清单顺序保存折外预测，检查重复、缺失样本并合并各折。 |
| [engine.py](source/engine/engine.py) | 训练和验证共用 `forward_batch()`，推理也复用 `model_output()` 和 `predictions_from_logits()`。 |

自定义 `data.dataset._target_` 接收以样本 ID 为键、保持 CSV 顺序的映射 `rows` 和 `transform`，推理时还会传入 `predict=True`。验证集和推理集须保持清单顺序。目录推理支持灰度和 RGB 图片。

项目使用 [Hydra 执行白名单](https://hydra.cc/docs/advanced/execution_whitelist/)。新增自定义 `_target_` 时，先核对实现，再把允许的完整 Python 路径加入 [configs/__init__.py](configs/__init__.py) 的 `EXECUTION_WHITELIST`。如果工厂返回可调用对象，还需允许该对象的实际类型。

[loss.py](source/engine/loss.py) 每折创建一次损失函数，按样本数加权计算平均损失。[metrics.py](source/engine/metrics.py) 中的 `metric()` 通过 Hydra 实例化 [metric.acc](configs/metric/metric.yaml) 配置的 `MulticlassAccuracy`。默认采用 `average: micro`，即预测正确的样本占比。训练、验证和 OOF 分别累计，合并各折后重新计算整体准确率。

默认按 `val/acc` 选择最佳权重。设置 `metric.monitor=val/loss metric.mode=min` 可改为按验证损失选优，日志仍记录损失和准确率。此时删除 `metric.acc` 可只记录损失。训练中的验证受 `trainer.limit_val_batches` 和 `trainer.overfit_batches` 控制。OOF 在所选折全部训练结束后覆盖各自完整的验证集，设置 `oof=false` 仍会正常验证。

### 更换任务时的输出约定

默认示例是 2D 分类。[engine.py](source/engine/engine.py) 的 `model_output()` 从模型返回值中取分类分数。张量直接使用，字典取 `logits`，元组或列表取第一项。若主输出在别处，改这里即可同步训练、验证和推理。多个输出共同参与损失时，在 `forward_batch()` 中处理。

`train_one_epoch()` 和 `valid_one_epoch()` 都返回 `(scores, loss, logits, targets)`。默认 `scores` 为 `{"acc": ...}`，关闭指标时为 `{}`。`loss` 是按样本数加权的整轮平均损失。训练入口将损失和指标一起记录，例如 `val/loss` 和 `val/acc`。自定义指标名可以写成 `head/quality`，再设置 `metric.monitor=val/head/quality` 和 `metric.mode` 用于早停和保存权重。

`logits` 和 `targets` 是按本进程实际处理的批次顺序拼接的 CPU 张量，已脱离计算图。分布式训练会同步指标和损失，各进程只保留自己的输出。默认 [OOF](source/engine/engine.py) 和体积聚合通过 `predictions_from_logits()` 将原始分类分数转换为概率。独立推理的 [CSV 写入](source/dataset/io.py) 保留 `prediction` 和 `prob_*` 列。

## 数据与训练

[train.yaml](configs/train.yaml) 是训练和分折的主配置。每个子目录只有一个同名 YAML。调度器的公共参数放在 `_shared_` 下，具体预设可以覆盖。例如在 [loss/loss.yaml](configs/loss/loss.yaml) 中添加损失函数，再在 `defaults` 里选择。`defaults` 选择组件，`training` 集中管理常用训练参数，`trainer` 设置设备、精度和运行方式。例如 `optimizer: adamw` 会加载 [optimizer/optimizer.yaml](configs/optimizer/optimizer.yaml)，学习率由 `training.lr` 设置。`training.weight_decay` 为 `null` 时沿用优化器的默认值，设为 `0` 可关闭权重衰减。命令行可以写 `lr=0.01` 或 `training.lr=0.01`，Python 调用 `hydra.compose` 时使用完整路径。运行 `python source/train.py --cfg job --resolve -p optimizer` 可以查看 AdamW 的实际参数。

训练、[推理](configs/jobs/jobs.yaml) 和 [导出](configs/jobs/jobs.yaml) 共用 [model](configs/model)。训练和推理还共用 [数据](configs/data/data.yaml)和 [预处理](configs/transforms/transforms.yaml)。训练和推理共用批大小、加载进程数、设备和精度。推理和导出沿用训练选择的模型、类别数和输入尺寸。可以在当前命令中单独覆盖。[分折](configs/train.yaml) 与训练共用 [CSV 列映射](configs/schema/schema.yaml)。分折和训练共用 `train.yaml` 中的 `training.seed`。分折参数集中在 `gen_fold` 下。命令行的 `seed=0` 只覆盖当前进程，已有的折分表不会自动变化。分折命令使用 `columns.filepath=image`，训练使用 `data.columns.filepath=image`。

[train.yaml](configs/train.yaml) 中的 `ckpt_path`、`oof`、`training.ema` 和 `training.swa` 控制续训、折外预测和权重平均。同一文件还设置[回调](configs/callbacks)、任务名、运行名称和标签。[Hydra 配置](configs/hydra/hydra.yaml) 控制输出目录和日志。Python 中先用 `hydra.initialize_config_dir(config_dir=str(CONFIG_DIR))` 初始化，再调用 `hydra.compose(config_name="train")`。`CONFIG_DIR` 从 `configs` 导入。

准备好 `data/fold.csv` 后，运行 `python source/train.py`。在 [train.yaml](configs/train.yaml) 中直接选择训练组件。默认使用 AdamW、余弦调度和 CSV。运行 `python -m pip install -e '.[swanlab]'` 后，使用 `logger=swanlab` 离线记录，追加 `logger.swanlab.mode=online` 可在线记录。

训练时用 `grayai.utils.log_config` 打印配置并隐藏 Python 警告。[日志配置](configs/logger/logger.yaml) 通过 Hydra 选择 GrayAI 的 `CSVLogger`、`SwanLabLogger` 和 `WandBLogger`。每折的 `csv/metrics.csv` 记录训练、验证和 OOF 指标。OOF 在训练跟踪会话结束后执行，结果写入本地 CSV 和交叉验证报告。每折的 `csv/hparams.yaml` 保存训练参数。主进程使用 [GrayAI](https://graymedicalcomputinglaboratory.github.io/Gray/api/callbacks/index.html?lang=zh-CN) 显示模型摘要和训练进度。每轮计时、可选的 EMA、早停（`EarlyStopping`）和权重保存（`SaveCheckpoint`）也使用 GrayAI。`callbacks` 控制早停和权重保存，`logger=[]` 可关闭实验记录。

用 [train.yaml](configs/train.yaml) 选择组件，临时调整可直接用命令行覆盖。例如 `model=resnet18` 只切换到[预训练 ResNet18](configs/model/model.yaml)，学习率、训练轮数和记录方式仍沿用训练配置。首次运行可能下载权重。

```bash
python source/train.py model=resnet18
python source/train.py model=resnet18 fold=1 logger=csv
python source/train.py -m model=resnet18 lr=0.001,0.0001
python source/train.py --info defaults-tree
python source/train.py epochs=7 --cfg job --resolve -p scheduler
```

[数据配置](configs/data/data.yaml) 用 `/schema/schema@_here_` 把列映射加载到 `data` 下。默认只计算 `acc`。只有体积标签且启用聚合时，验证和 OOF 按体积计算指标。验证批次上限会自动延长到完整体积。分折与训练、推理共用 [Hydra 日志配置](configs/hydra/hydra.yaml)，终端和 `logs/gen_fold_<时间戳>/gen_fold.log` 会显示分折策略及每折样本数。用 `hydra.run.dir` 可指定日志目录，`output` 单独指定折分 CSV 的路径。导出使用 [hydra/hydra.yaml](configs/hydra/hydra.yaml) 中的 `cli` 配置。

Hydra 直接调用 `timm.create_model`，通过 `model.model_name=resnet18` 切换网络。默认使用单通道，不下载预训练权重。旧全连接模型使用 `model=dense`。推理和导出需要匹配训练时的模型配置，导出也可指定 `config=/path/to/resolved.yaml`。

**已有分折表就直接传 `data.fold_csv=路径`**，训练不会重新分折。新划分从 1 开始，已有的 `0`、`03`、`valid` 等编号原样保留。固定划分为 `train` 和 `valid` 时，只跑 `fold=valid`。

文件路径相对于 CSV。省略 `sample_id` 时默认使用 `filepath`，同一文件的多个切片需各自指定唯一 ID。

```bash
python source/train.py data.fold_csv=data/demo/fold.csv fold=all lr=0.001 epochs=10 batch_size=128
```

<details>
<summary>CSV 示例与分折命令</summary>

默认使用 `data=images` 和 `transforms=images`。自有图片按 CSV 的 `filepath` 读取，灰度图不套用 MNIST 均值和标准差。仅含样本编号的表使用 `indexed_dataset`，可在 [schema.yaml](configs/schema/schema.yaml) 中设为 `null` 来关闭此功能。使用 MNIST 归一化时，训练和推理都选 `transforms=mnist`。MNIST 只需 `sample_id,fold`。自有图像的 `target` 从 0 开始，训练时设置 `num_classes`，并让模型输入尺寸匹配图像。

直接在 [transforms.yaml](configs/transforms/transforms.yaml) 编辑 Albumentations 操作。`train.transforms` 用于训练，`valid.transforms` 用于验证、OOF 和推理。两者共用 `resize` 和 `normalize`，最后用 `ToTensorV2` 转张量。默认不翻转，设置 `transforms.train.transforms.0.p=0.5` 可开启随机水平翻转。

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
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 source/train.py trainer.accelerator=gpu data.fold_csv=$folds fold=1 batch_size=128
CUDA_VISIBLE_DEVICES=0 python source/train.py data.fold_csv=$folds fold=all
CUDA_VISIBLE_DEVICES=0,1 python source/train.py data.fold_csv=$folds fold=1,2
CUDA_VISIBLE_DEVICES=0,1 python source/train.py data.fold_csv=$folds fold=all
python -m pip install -e '.[swanlab]'
python source/train.py data.fold_csv=$folds fold=1 logger=csv,swanlab scheduler=cosine scheduler.warmup_epochs=2 trainer.accumulate_grad_batches=4 ema=true
```

</details>

<details>
<summary>按组汇总 2D 图片预测</summary>

每张图片独立训练和推理。同一 `volume_id` 的图片放在同一折，提供 `slice_id` 和 `volume_target`。可通过 `aggregation=mean` 汇总每组预测。

```bash
python source/train.py data.fold_csv=data/slices.csv num_classes=2 aggregation=mean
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

使用 `swa=true swa_start=3 swa_lr=0.0001` 从第 3 轮开始由 GrayAI 更新平均权重并接管学习率调度。`swa_anneal_epochs` 默认是 10。EMA 与 SWA 互斥。

余弦和 Plateau 都使用 timm 内置的线性预热。在 [scheduler.yaml](configs/scheduler/scheduler.yaml) 的 `_shared_` 中设置 `warmup_epochs` 和 `warmup_lr`。默认关闭预热。设为 `warmup_epochs: 2` 时，前两轮从 `warmup_lr` 升到 `training.lr`。余弦调度的 `T_max` 包含预热轮数，默认跟随 `training.epochs`。使用 `scheduler.interval=step` 时按实际优化器更新次数推进。延长训练时，学习率按已完成的进度在新曲线上重新定位。

续训使用完整的 `last.ckpt` 和原划分，`epochs` 是目标总轮数。`run.json` 记录权重和本地源码快照的位置。GrayAI 将快照保存在每折的 `repro/snapshot/` 目录，重复保存时自动编号。仅在可信快照中运行复现命令，原数据、环境和权重需另行保留。

```bash
fold="$run/fold_1"
python source/train.py fold=1 data.fold_csv="$run/fold.csv" ckpt_path="$fold/checkpoints/last.ckpt" epochs=3 trainer.accelerator=cpu
python -m pip install -e '.[onnx]'
python source/export_onnx.py checkpoint="$fold/checkpoints/best.ckpt" output=model.onnx 'shape=[1,28,28]'
work=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_path"])' "$fold/run.json")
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
<summary>实验与交叉验证</summary>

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
<summary>数据集与模型</summary>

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
<summary>设备、精度与训练控制</summary>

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
<summary>优化器、调度器、损失与指标</summary>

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
<summary>进度条、模型保存与早停</summary>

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
<summary>实验记录器</summary>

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
<summary>路径与自定义组件</summary>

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

> **代码来源**：本仓库基于 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 改编，保留上游 [MIT 许可证和版权声明](LICENSE)。这是独立维护的原生 PyTorch 版本，版本号仅适用于本仓库，并非上游官方发布。
