# PyTorch Hydra Template · v0.2.1

> **代码来源**：本仓库基于 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 改编，保留上游 [MIT 许可证和版权声明](LICENSE)。这是独立维护的原生 PyTorch 版本，版本号仅适用于本仓库，并非上游官方发布。

## 与上游的区别

本版沿用上游的 Hydra 配置分组、训练与评估入口以及 MNIST 示例，把 Lightning 的训练控制逻辑改为可直接阅读和修改的 [PyTorch 训练引擎](src/engine)。如果你想调整反向传播、指标汇总或检查点策略，可以从 [trainer.py](src/engine/trainer.py) 和 [callbacks.py](src/engine/callbacks.py) 开始。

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
.\.venv\Scripts\python.exe src/train.py debug=fdr
.\.venv\Scripts\python.exe src/train.py trainer.max_epochs=1 logger=csv seed=0
```

也可在已激活的虚拟环境里用 `python -m pip install -r requirements.txt` 安装，或用 `conda env create -f environment.yaml` 创建环境。依赖及命令入口统一定义在 `pyproject.toml`。安装后 `train_command` 和 `eval_command` 分别等价于执行 `src/train.py` 和 `src/eval.py`。

首次运行会下载 MNIST 至 `data/`。默认在 CPU 上训练 10 轮，batch size 为 128，Adam 初始学习率为 0.001。为保持旧实验可比性，仍按种子 42 合并并重新划分 70,000 个样本（55,000 / 5,000 / 10,000）。**这不是 MNIST 官方测试划分**，不应与官方测试集结果直接比较。

## 常用命令

以下示例假设已激活环境。Hydra 用 `+` 添加配置中没有的字段，用 `++` 添加或覆盖。

```bash
python src/train.py experiment=example
python src/train.py debug=limit
python src/train.py debug=overfit
python src/train.py debug=profiler
python src/train.py trainer=ddp_sim
python src/train.py trainer=gpu +trainer.precision=16-mixed
python src/train.py trainer=ddp trainer.devices=2
python src/train.py trainer=mps
python src/train.py -m model.optimizer.lr=0.001,0.003
python src/train.py -m hparams_search=mnist_optuna hydra.sweeper.n_trials=3
```

GPU 需安装匹配的 CUDA 版 PyTorch 和 torchvision。多进程由入口自动启动，不要再套一层 `torchrun`。当前支持单机 CPU/Gloo 和单机多 GPU，优先使用 NCCL。全局 batch size 必须能被进程数整除。`debug=fdr` 只跑各阶段一个批次，不写检查点或实验日志；`debug=profiler` 报告各阶段耗时。

## 保存、续训与评估

默认输出在 `logs/train/runs/<时间>/`。检查点位于 `checkpoints/`，其中 `last.ckpt` 是最后一轮，`epoch_*.ckpt` 按 `val/acc` 保留最佳轮次。训练后自动以最佳权重测试。无检查点回调时使用当前权重。

```bash
python src/train.py trainer.max_epochs=1 hydra.run.dir=logs/example
python src/eval.py ckpt_path=logs/example/checkpoints/last.ckpt
python src/train.py ckpt_path=logs/example/checkpoints/last.ckpt trainer.max_epochs=3
```

`max_epochs` 是目标总轮数，不是追加轮数。评估和恢复时要使用相同的网络配置。原生完整检查点保存模型、优化器、调度器、梯度缩放器、轮数、全局步数、早停和最佳分数、数据模块及主进程随机状态。恢复粒度为 epoch，不支持在批次或时间间隔中间恢复。老版本文件若能用 `weights_only=True` 读取且键名匹配，可通过 `state_dict` 评估；不保证旧框架完整快照能直接续训。不要为未知来源的文件关闭安全加载。

`logger=csv` 在输出目录生成 `csv/metrics.csv` 和 `csv/hparams.yaml`。可选 `logger=tensorboard` 需要安装 `tensorboard`。W&B、MLflow、Aim、Comet 和旧版 Neptune 是按需导入的 SDK 适配器，需要相应软件包和服务支持；密钥由 SDK 从环境读取。没有启用远程日志时不连接这些服务。

## 原接口与本地实现

| 原项目使用的功能 | 本地实现 |
| --- | --- |
| `Trainer.fit/test`、设备迁移、自动优化、精度、梯度裁剪 | [trainer.py](src/engine/trainer.py) 的 `fit`、`_train_epoch`、`_evaluate`、`test` |
| `LightningModule`、训练/验证/测试步骤、优化器 | [mnist_module.py](src/models/mnist_module.py) 的 `MNISTModule(nn.Module)`；各步骤返回损失、预测和标签 |
| `LightningDataModule`、`save_hyperparameters` | [mnist_datamodule.py](src/data/mnist_datamodule.py) 的普通 Python 类和显式参数，保留 `prepare_data/setup/teardown` 与三个加载器 |
| `self.log`、`MeanMetric`、`Accuracy`、`MaxMetric` | `Trainer._accumulate/_record` 用样本数加权，跨进程先汇总再相除，提供 `callback_metrics` 和 `val/acc_best` |
| `ModelCheckpoint`、`EarlyStopping`、Rich 摘要与进度 | [callbacks.py](src/engine/callbacks.py)；早停按验证检查次数计数，Top-K 按轮末指标保存 |
| 日志和超参数 | [loggers.py](src/engine/loggers.py)、[logging_utils.py](src/utils/logging_utils.py)；由 [run.py](src/engine/run.py) 统一关闭 |
| `seed_everything`、DDP、主进程日志 | [distributed.py](src/engine/distributed.py)、[pylogger.py](src/utils/pylogger.py) |

这里实现的是模板实际使用的训练流程，不是通用框架的完整兼容层。新增任务时先替换 `src/data` 和 `src/models`，再修改 `configs/data` 与 `configs/model`。非分类任务还需替换指标累计逻辑和 CSV 字段。配置中的 `_target_` 指向可导入的本地类或 PyTorch 对象。

## 验证

```bash
python -m pytest -q
python -m pytest -k "not slow"
ruff check .
ruff format --check .
```

测试包含数据划分、训练与评估一致性、恢复与连续训练参数比较、早停、Top-K、日志、双进程 CPU 和 Hydra/Optuna 多次运行。GPU、TensorBoard、W&B 用例根据环境启用。

迁移参考：[API 索引](https://lightning.ai/docs/pytorch/stable/optional-api/api)、[Trainer](https://lightning.ai/docs/pytorch/stable/common/trainer.html)、[模型](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html)、[数据](https://lightning.ai/docs/pytorch/stable/data/datamodule.html)、[检查点](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.ModelCheckpoint.html)、[早停](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.EarlyStopping.html)、[日志](https://lightning.ai/docs/pytorch/stable/extensions/logging.html)。

## 版本记录

- **v0.2.1**：补充上游来源、迁移说明、克隆命令与 Python 包元数据。训练引擎和配置沿用 v0.2.0 的本地实现。
- **v0.2.0（本地开发版）**：将训练、评估、日志、回调和单机分布式执行迁移到原生 PyTorch，保留 Hydra 配置入口。
