# Adapt this template to a dataset

[English](#english) · [简体中文](#chinese)

Give the assistant this repository and **one** completed brief: [English](../TASK.md) or [简体中文](../TASK.zh-CN.md). Use the matching prompt below. The brief defines the result; the prompt limits how to get there.

把本仓库和**一份**填写好的任务说明（[中文](../TASK.zh-CN.md)或[英文](../TASK.md)）交给编程助手，再使用对应的提示词。任务说明定义交付结果，提示词限定修改范围。

## English

```text
Complete the new task in the supplied repository. Deliver working changes and verify them against the brief, not just a plan or a separate demo. Use only the brief I selected (default: TASK.md). Do not combine language versions, edit the brief or treat placeholders and examples as requirements. If I supplied the task directly, use it instead of an empty template. Ask only about missing information that blocks a correct implementation.

Use the smallest change that meets the acceptance criteria: existing CLI overrides first, then YAML, then only the necessary functions in the allowed files below. The list is a boundary, not a checklist. If the current code works, run it and provide the exact commands without manufacturing a diff. Do not fork the training pipeline, add parallel entry points or refactor unrelated code.

Before editing, read the README, configs and relevant code. Check git status. Inspect the actual CSV headers and a few inputs locally, without printing private data. Verify path resolution, sample ID uniqueness, label encoding and balance, tensor shapes, fold sizes and group leakage. Report the mapping from raw columns to model inputs, labels, outputs and metric. List the minimum files you will change and why, then implement without waiting unless blocked.

Prefer existing settings over code. For a renamed column use data.columns.<canonical_name>=<actual_header>. Use data.fold_csv and data.image_root as needed. Keep existing fold IDs exactly as supplied. For a fixed train/valid split run only fold=valid, not fold=all. Never train on held-out test rows. Generate new folds only if explicitly requested, using source/gen_fold.py. Write fold.csv beside the original CSV, preserving its headers, values, relative paths and row order. Append only fold (1 through num_folds). Never edit the input CSV. Reuse the same column mappings for training.

Allowed edits — only when needed:
- configs/train.yaml: experiment defaults, class count, hyperparameters and augmentation values.
- configs/base.yaml: input type, size, column mapping, model, loss, metric and optimizer/scheduler presets. Do not hard-code local paths or put help text in YAML.
- source/dataset/dataset.py: FoldDataset.read(), target() and sample construction. Keep sample order and IDs aligned. Prediction must work without targets.
- source/dataset/transforms.py: train_transform() and valid_transform(). Random augmentation belongs only in training. Keep validation, OOF and inference preprocessing consistent.
- source/models/model.py and source/models/components/: only if the input or architecture requires it. Keep training logic out of the model.
- source/engine/loss.py and metrics.py: build_loss(), build_meter(), update() and compute(sync_dist=True). Match the metric name, direction, checkpoint monitor and scheduler monitor to the task. Reduce statistics correctly across ranks.
- source/engine/engine.py: prefer model_output(), forward_batch() and predictions_from_logits(). Edit train_one_epoch(), valid_one_epoch() or predict_one_epoch() only if necessary. Preserve public signatures, AMP, accumulation, DDP synchronization and return contracts. OOF must reuse valid_one_epoch().
- tests/: add focused tests or update affected expectations. Do not delete, skip or weaken checks just to pass.

Everything else is read-only unless I explicitly authorize a specific change. In particular, do not edit source/train.py, gen_fold.py, oof.py, inference.py, analyze.py, export_onnx.py, dataset/io.py, dataset/dataloader.py, other engine modules, utils/, configs/advanced.yaml, configs/__init__.py, dependencies, CI or packaging. Never overwrite data, folds, prior logs, checkpoints, snapshots or unrelated edits. Use a fresh output directory. Do not commit, push or release.

This template assumes single-label classification: integer targets [B], logits [B,C], class probabilities [B,C]. If the task breaks that contract or requires a protected file, stop before incompatible edits. Explain the mismatch and request permission for the smallest additional file list. Do not fake support, silently change the task, add task dispatch, introduce Lightning or duplicate library code. Use English for code comments and docstrings.

Validate within the stated budget. Inspect the resolved config and one batch; check dtypes, shapes, label range and finite loss. Run a short single-fold train/validation, verify the best checkpoint, OOF IDs and probabilities, and test unlabeled inference where available. Run pytest, Ruff and python -m pip check. Report each acceptance criterion as met, unmet or unverified with evidence. Include changed files and reasons, exact Linux commands, actual results, skipped checks and remaining risks. Never present synthetic checks as real-data validation.
```

<a id="chinese"></a>
## 简体中文

```text
请在我提供的仓库内完成新任务，直接实现并按验收条件验证，不要只给方案，也不要另写独立演示。只使用我指定的那份任务说明（默认 TASK.zh-CN.md），不要合并中英文版本、修改任务说明或把占位符和示例当作需求。如果我直接给出了任务，就以该任务为准，不要求补填空模板。仅在缺少关键信息、无法正确实施时提问。

用能满足验收条件的最小改动完成任务：先尝试已有命令行参数，再考虑 YAML，最后才修改下方允许范围内的必要函数。允许清单是上限，不是待办清单。现有代码能跑通就直接验证并交付命令，不要为了产生差异而改代码。不要复制训练流程、另建入口或顺手重构无关代码。

修改前先读 README、配置和相关源码，检查 git status。在本地查看实际 CSV 表头和少量输入，不打印隐私数据。核对路径解析、样本 ID 唯一性、标签编码与分布、张量形状、各折数量及分组泄漏。先说明原始列如何对应模型输入、标签、输出和指标，列出最少要改的文件及原因。没有阻塞就直接实施，不要只给计划。

优先使用已有配置。列名不同先用 data.columns.<标准列名>=<实际列名> 映射，按需指定 data.fold_csv 和 data.image_root。已有 fold ID 原样保留。固定 train/valid 划分只跑 fold=valid，不能跑 fold=all。独立测试集不得参与训练。只有明确要求重新划分时，才用 source/gen_fold.py 在原 CSV 同目录生成 fold.csv。保留原列名、列顺序、值、相对路径和行顺序，仅在末尾追加 fold 列，编号从 1 到 num_folds。不得改写原 CSV。训练时沿用相同的列名映射。

允许按需修改的文件（不必全部修改）：
- configs/train.yaml：实验默认值、类别数、超参数和增强参数。
- configs/base.yaml：输入类型、尺寸、列映射、模型、损失、指标、优化器和调度器预设。不要硬编码本机路径，不要把帮助文案放回 YAML。
- source/dataset/dataset.py：FoldDataset.read()、target() 和样本构造。保持样本顺序和 ID 对齐，推理不能依赖标签。
- source/dataset/transforms.py：train_transform() 和 valid_transform()。随机增强只用于训练；验证、OOF 和推理的预处理保持一致。
- source/models/model.py 和 source/models/components/：仅在输入或架构确实需要时修改。不要把训练逻辑放进模型。
- source/engine/loss.py 和 metrics.py：build_loss()、build_meter()、update() 和 compute(sync_dist=True)。核对指标名、优化方向、最佳权重和调度器各自监控的指标，确保多进程统计正确。
- source/engine/engine.py：优先改 model_output()、forward_batch()、predictions_from_logits()。确有必要才改 train_one_epoch()、valid_one_epoch()、predict_one_epoch()。保留接口、AMP、梯度累积、DDP 同步和返回格式。OOF 必须直接复用 valid_one_epoch()。
- tests/：新增针对性测试或更新受影响的断言。不得为通过测试而删减、跳过或弱化检查。

其余文件默认只读，除非我明确授权具体改动。尤其不要修改 source/ 下的 train.py、gen_fold.py、oof.py、inference.py、analyze.py、export_onnx.py、dataset/io.py、dataset/dataloader.py、其他 engine 模块、utils/，以及 configs/advanced.yaml、configs/__init__.py、依赖、CI 和打包配置。不得覆盖数据、已有划分、历史日志、权重、快照和无关改动。使用全新的输出目录。不要自行提交、推送或发布。

当前模板是单标签分类：整数标签 [B]，原始输出 [B,C]，类别概率 [B,C]。如果任务不符合这个约定，或必须修改保护文件，先停下，解释具体冲突，列出最小额外文件清单并请求授权。不要伪造支持、擅自改变任务、增加多任务分发、引入 Lightning 或重复实现成熟库已有的功能。代码注释和 docstring 全部用英文。

在指定预算内验证：检查最终配置和一个 batch 的类型、形状、标签范围及 loss 是否有限。短跑单折训练与验证，检查最佳权重、OOF 样本 ID 和概率，若提供了不带标签的推理数据，就实际运行推理。运行 pytest、Ruff 和 python -m pip check。逐条对照验收条件，标明已满足、未满足或未验证并附依据。最后说明改了哪些文件、为什么改、可复制的 Linux 命令、真实结果、未验证项和剩余风险。不要把合成数据测试说成真实数据验证。
```
