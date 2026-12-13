<h1 align="center">PyTorch Hydra Template · v0.3.0</h1>

<div align="center">

[English](README.md) | **简体中文**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Hydra](https://img.shields.io/badge/Config-Hydra_1.3-89B8CD)](https://hydra.cc/)
[![DDP](https://img.shields.io/badge/DDP-torchrun-EE4C2C)](source/engine/distributed.py)
[![SwanLab](https://img.shields.io/badge/Tracking-SwanLab-635BFF)](configs/logger/swanlab.yaml)
[![Ruff](https://img.shields.io/badge/Code_style-Ruff-261230?logo=ruff)](https://docs.astral.sh/ruff/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit)](.pre-commit-config.yaml)
<br>
[![Tests](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/test.yml)
[![Code quality](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/code-quality-main.yaml/badge.svg?branch=main)](https://github.com/jermmy19998/pytorch_hydra_template/actions/workflows/code-quality-main.yaml)
[![Coverage](https://codecov.io/gh/jermmy19998/pytorch_hydra_template/branch/main/graph/badge.svg)](https://codecov.io/gh/jermmy19998/pytorch_hydra_template)
[![MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/jermmy19998/pytorch_hydra_template/pulls)
[![Contributors](https://img.shields.io/github/contributors/jermmy19998/pytorch_hydra_template)](https://github.com/jermmy19998/pytorch_hydra_template/graphs/contributors)

</div>

用原生 PyTorch 和 Hydra 搭建深度学习项目，支持单卡训练、分布式训练和交叉验证。🚀

[Fork 本仓库](https://github.com/jermmy19998/pytorch_hydra_template/fork) 开始你的项目，欢迎[提出建议或反馈问题](https://github.com/jermmy19998/pytorch_hydra_template/issues)！

> **代码来源**：本仓库基于 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 改编，保留上游 [MIT 许可证和版权声明](LICENSE)。这是独立维护的原生 PyTorch 版本，版本号仅适用于本仓库，并非上游官方发布。

## 与上游的区别

本版沿用上游的 Hydra 配置分组、训练与推理入口以及 MNIST 示例，把 Lightning 的训练控制逻辑改为可直接阅读和修改的 [PyTorch 训练引擎](source/engine)。如果你想调整反向传播、指标汇总或检查点策略，可以从 [engine.py](source/engine/engine.py) 和 [callbacks.py](source/engine/callbacks.py) 开始。

这是一个 MNIST 分类示例。Hydra 组合 YAML 并创建对象；训练、反向传播、验证、日志、分布式通信和权重恢复由项目代码显式执行。不需要安装 Lightning、Fabric、TorchMetrics 或 lightning-utilities。

## 运行

```bash
git clone https://github.com/jermmy19998/pytorch_hydra_template.git
cd pytorch_hydra_template
```

使用 Python 3.11 或 3.12。Windows PowerShell 在仓库根目录执行以下命令。已有 `.venv` 时可直接运行最后两条。

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe source/train.py debug=fdr
.\.venv\Scripts\python.exe source/train.py trainer.max_epochs=1 logger=csv seed=0
```

也可在已激活的虚拟环境里用 `python -m pip install -r requirements.txt` 安装，或用 `conda env create -f environment.yaml` 创建环境。依赖及命令入口统一定义在 `pyproject.toml`。安装后（包括目录迁移后重新安装），在虚拟环境中可从仓库外运行 `train_command` 和 `inference_command`，分别对应 `source/train.py` 和 `source/Inference.py`。在仓库根目录也可以用 `python -m source.train` 和 `python -m source.Inference`。Linux 下注意 `Inference` 首字母大写。

首次运行会下载 MNIST 至 `data/`。默认在 CPU 上训练 10 轮，batch size 为 128，Adam 初始学习率为 0.001。为保持旧实验可比性，仍按种子 42 合并并重新划分 70,000 个样本（55,000 / 5,000 / 10,000）。**这不是 MNIST 官方测试划分**，不应与官方测试集结果直接比较。

## 命令行帮助

训练和推理两个入口均支持 `-h`、`--help`。帮助会显示示例、可选配置组和当前配置，不会启动训练或下载数据。安装项目后也可以使用 `train_command --help` 和 `inference_command --help`。

```bash
python source/train.py --help
python source/Inference.py --help
python source/train.py --cfg job trainer=ddp logger=swanlab
python source/train.py --hydra-help
torchrun --help
```

`--cfg job` 只打印合并后的任务配置，适合在训练前检查参数。`--hydra-help` 查看 Hydra 的参数，`torchrun --help` 查看进程启动选项。

## SwanLab 实验记录

在仓库根目录安装可选依赖。以下命令使用[默认离线配置](configs/logger/swanlab.yaml)，无需登录，不上传数据：

```bash
python -m pip install -e ".[swanlab]"
python source/train.py logger=swanlab logger.swanlab.project=mnist logger.swanlab.name=baseline trainer.max_epochs=1
```

每次运行的 `swanlog/` 目录保存超参数和指标，默认位置为 `logs/train/runs/<时间>/swanlog/`。DDP 只在全局 rank 0 创建一个实验。`debug=fdr` 会禁用日志，检查 SwanLab 请用上面的单轮训练命令。若要同步到云端，请先登录并显式选择在线模式：

```bash
swanlab login
python source/train.py logger=swanlab logger.swanlab.mode=online
```

## 直接使用单轮训练和验证函数

[engine.py](source/engine/engine.py) 对外提供两个单轮函数。准备好已移到目标设备的模型、数据加载器、损失函数和优化器后，可直接调用，不必创建 `Trainer` 或加载 Hydra：

```python
from source.engine import train_one_epoch, valid_one_epoch

for epoch in range(num_epochs):
    train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_metrics = valid_one_epoch(model, val_loader, criterion, device)
    print(epoch, train_metrics, val_metrics)
```

两个函数都返回 `{"loss": ..., "acc": ...}`。`valid_one_epoch` 不更新参数，测试也复用它。默认按分类任务处理 `(images, targets)`，损失函数应返回批次均值。需要修改训练步骤时编辑这两个函数即可。

[train.py](source/train.py) 中的 `main()` 负责命令行启动，`train(cfg)` 负责 epoch 循环、验证和早停。[oof.py](source/utils/oof.py) 中的 `with_folds` 按配置依次训练各折并汇总结果。DDP 下，同一次实验的各折共用进程组，每折重新创建模型和优化器。同一入口处理验证和测试的批次限制、精度与计时。[engine.py](source/engine/engine.py) 中的两个单轮函数共用 `_forward_batch` 完成数据迁移、前向传播、损失计算和指标更新，只有 `train_one_epoch` 做反向传播并更新参数。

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
python source/train.py trainer=gpu +trainer.precision=16-mixed
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp
python source/train.py trainer=mps
python source/train.py -m model.optimizer.lr=0.001,0.003
python source/train.py -m hparams_search=mnist_optuna hydra.sweeper.n_trials=3
```

GPU 需安装匹配的 CUDA 版 PyTorch 和 torchvision。分布式任务由 `torchrun` 创建进程，不再由训练脚本自行拉起子进程。CPU 使用 Gloo，CUDA 优先使用 NCCL。全局 batch size 必须能被进程数整除。`debug=fdr` 只跑各阶段一个批次，不写检查点或实验日志；`debug=profiler` 报告各阶段耗时。

### 在 WSL 中使用 torchrun

```bash
source .venv/bin/activate
# 两个 CPU 进程，先跑一个批次检查配置
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp_sim debug=fdr
# 两张 GPU，完整训练并保存日志
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp logger=csv hydra.run.dir=logs/ddp
# 分布式评估
torchrun --standalone --nproc-per-node=2 source/train.py train=false test=true trainer=ddp ckpt_path=logs/ddp/checkpoints/last.ckpt
```

`trainer=ddp` 和 `trainer=ddp_sim` 默认 `devices: auto`，用 `--nproc-per-node` 控制本机进程数。若环境没有 `torchrun` 命令，使用 `python -m torch.distributed.run` 替代。单进程仍使用 `python source/train.py`。不要同时启动多个 Hydra 入口。

`LOCAL_RANK` 绑定本机 GPU，`RANK` 和 `WORLD_SIZE` 决定数据分片和全局指标汇总。只有全局 rank 0 运行 Hydra、写日志与检查点；其他进程接收同一份已解析的任务配置。顺序执行 `-m` 扫描时，每次实验独立创建并释放进程组。跨节点运行需要各节点能访问相同的代码、数据和检查点路径；当前仅验证了单机 CPU 双进程。

## 分层 K 折交叉验证

默认 `data.fold=null`，保留原有划分。指定从 0 开始的折号后，改用[分层 K 折](source/dataset/components/folds.py)，忽略 `train_val_test_split`。五折时，每折从官方训练集取 48,000 张训练、12,000 张验证，官方测试集的 10,000 张不参与分折。所有折保持相同的 `data.fold_seed=42`，训练随机性另由 `seed` 控制。

```bash
# Single fold / 只训练第 2 折
python source/train.py 'data.folds=[2]' test=false seed=42

# Selected folds / 从五折中选两折
python source/train.py 'data.folds=[0,3]' data.num_folds=5 test=false seed=42

# Complete five-fold run / 完整五折
python source/train.py 'data.folds=[0,1,2,3,4]' test=false seed=42 logger=csv hydra.run.dir=logs/cv

# Two GPUs per fold / 每折两张 GPU
torchrun --standalone --nproc-per-node=2 source/train.py trainer=ddp 'data.folds=[0,1,2,3,4]' test=false seed=42 logger=swanlab

# Evaluate one fold / 评估单折
python source/train.py train=false test=true data.fold=0 ckpt_path=logs/cv/fold_0/checkpoints/last.ckpt
```

`data.folds` 在一次实验内依次训练各折，Hydra `-m` 可留给不同超参数组合。各折重新创建模型、优化器和日志，输出到 `fold_<折号>/`。DDP 的所有进程共同训练同一折。旧命令 `data.fold=2` 仍直接写入运行目录，不能与 `data.folds` 同时使用。续训时一次只恢复一折，保持划分参数一致。建议 `test=false`，避免每折训练后反复评估测试集。

[OOF](source/utils/oof.py) 在主进程上使用选中的最佳权重重新预测该折完整验证集，没有保存最佳权重时用最后的模型，`fast_dev_run` 跳过。合并的 `oof.csv` 包含原始训练样本编号、折号、标签、预测类别和各类概率。`cv_results.csv` 记录各折准确率和权重路径，`cv_summary.json` 记录折均值、总体标准差、按样本计算的整体准确率和覆盖情况。只跑部分折会标记 `complete: false`。重复实验请换输出目录。

## 单模型与多折集成推理

[Inference.py](source/Inference.py) 使用单进程。`cv_dir`、`ckpt_path`、`ckpt_paths` **三选一**。指定 `cv_dir` 时按 `cv_results.csv` 中记录的权重推理，不会把同一折的最佳权重和最后一轮重复计入。模型结构要与训练时一致。集成时先平均各模型的 softmax 概率，再选概率最大的类别。

```bash
# All recorded folds / 全部已训练折
python source/Inference.py cv_dir=logs/cv output_file=logs/cv/predictions.csv

# One or several folds / 单折或指定多折
python source/Inference.py cv_dir=logs/cv 'folds=[0]' input_dir=images
python source/Inference.py cv_dir=logs/cv 'folds=[0,2]' input_dir=images

# Explicit checkpoints / 直接指定权重
python source/Inference.py ckpt_path=logs/cv/fold_0/checkpoints/last.ckpt
python source/Inference.py 'ckpt_paths=[a.ckpt,b.ckpt]' input_dir=images
```

不传 `input_dir` 时使用官方 MNIST 测试图像。传入目录时递归读取图片，转为 28×28 灰度图并按 MNIST 归一化。`predictions.csv` 包含相对文件名或测试集编号、预测类别和各类概率。

## 保存、续训与测试

`train=false test=true` 只加载已有权重计算测试指标，不创建优化器；必须提供 `ckpt_path`。需要导出预测概率时使用 `Inference.py`。

默认输出在 `logs/train/runs/<时间>/`。检查点位于 `checkpoints/`，其中 `last.ckpt` 是最后一轮，`epoch_*.ckpt` 按 `val/acc` 保留最佳轮次。训练后自动以最佳权重测试。无检查点回调时使用当前权重。

```bash
python source/train.py trainer.max_epochs=1 hydra.run.dir=logs/example
python source/train.py train=false test=true ckpt_path=logs/example/checkpoints/last.ckpt
python source/train.py ckpt_path=logs/example/checkpoints/last.ckpt trainer.max_epochs=3
```

`max_epochs` 是目标总轮数，不是追加轮数。评估和恢复时要使用相同的网络配置。原生完整检查点保存模型、优化器、调度器、梯度缩放器、轮数、全局步数、早停和最佳分数、数据模块及主进程随机状态。恢复粒度为 epoch，不支持在批次或时间间隔中间恢复。老版本文件若能用 `weights_only=True` 读取且键名匹配，可通过 `state_dict` 评估；不保证旧框架完整快照能直接续训。不要为未知来源的文件关闭安全加载。

`logger=csv` 在输出目录生成 `csv/metrics.csv` 和 `csv/hparams.yaml`。可选 `logger=tensorboard` 需要安装 `tensorboard`。W&B、MLflow、Aim、Comet 和旧版 Neptune 是按需导入的 SDK 适配器，需要相应软件包和服务支持；密钥由 SDK 从环境读取。没有启用远程日志时不连接这些服务。

## 原接口与本地实现

| 原项目使用的功能 | 本地实现 |
| --- | --- |
| `train` / `train=false test=true`、设备迁移、自动优化、精度、梯度裁剪 | [engine.py](source/engine/engine.py) 的 `train_one_epoch`、`valid_one_epoch` 与 [train.py](source/train.py) |
| `LightningModule`、训练/验证/测试步骤、优化器 | [model.py](source/models/model.py) 的 `MNISTModule(nn.Module)`；前向传播返回 logits，单轮函数计算损失和准确率 |
| `LightningDataModule`、`save_hyperparameters` | [mnist_datamodule.py](source/dataset/mnist_datamodule.py) 的普通 Python 类和显式参数，保留 `prepare_data/setup/teardown` 与三个加载器 |
| `self.log`、`MeanMetric`、`Accuracy`、`MaxMetric` | `ClassificationMetrics` 用样本数加权，跨进程先汇总再相除，提供 `metrics` 和 `val/acc_best` |
| `ModelCheckpoint`、`EarlyStopping`、Rich 摘要与进度 | [callbacks.py](source/engine/callbacks.py)；早停按验证检查次数计数，Top-K 按轮末指标保存 |
| 日志和超参数 | [loggers.py](source/engine/loggers.py)、[logging_utils.py](source/utils/logging_utils.py)；由 入口脚本通过 `ExitStack` 统一关闭 |
| `seed_everything`、DDP、主进程日志 | [seed.py](source/utils/seed.py)、[distributed.py](source/engine/distributed.py)、[pylogger.py](source/utils/pylogger.py) |

[模型组件](source/models/components/simple_dense_net.py) 定义网络层，[model.py](source/models/model.py) 定义训练任务和优化器。[数据组件](source/dataset/components/transforms.py) 封装图像预处理，数据模块负责下载、划分与加载。

这里实现的是模板实际使用的训练流程，不是通用框架的完整兼容层。新增任务时先替换 `source/dataset` 和 `source/models`，再修改 `configs/data` 与 `configs/model`。非分类任务还需替换指标累计逻辑和 CSV 字段。配置中的 `_target_` 指向可导入的本地类或 PyTorch 对象。

## 验证

```bash
python -m pytest -q
python -m pytest -k "not slow"
ruff check .
ruff format --check .
```

测试包含数据划分、训练与仅测试权重时的指标一致性、恢复与连续训练参数比较、早停、Top-K、日志、双进程 CPU 和 Hydra/Optuna 多次运行。GPU、TensorBoard、W&B 用例根据环境启用。

迁移参考：[API 索引](https://lightning.ai/docs/pytorch/stable/optional-api/api)、[Trainer](https://lightning.ai/docs/pytorch/stable/common/trainer.html)、[模型](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html)、[数据](https://lightning.ai/docs/pytorch/stable/data/datamodule.html)、[检查点](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.ModelCheckpoint.html)、[早停](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.EarlyStopping.html)、[日志](https://lightning.ai/docs/pytorch/stable/extensions/logging.html)。

## 版本记录

- **v0.3.0**：包名从 `src` 迁移到 `source`，简化训练循环，新增单折和多折训练、OOF、集成推理及 SwanLab。移除独立评估入口，改用 `python source/train.py train=false test=true ckpt_path=...`。
- **v0.2.1**：补充上游来源、迁移说明、克隆命令与 Python 包元数据。训练引擎和配置沿用 v0.2.0 的本地实现。
- **v0.2.0（本地开发版）**：将训练、评估、日志、回调和单机分布式执行迁移到原生 PyTorch，保留 Hydra 配置入口。
