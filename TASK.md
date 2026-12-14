# Task brief / 任务说明

Fill in this section once per dataset, in English or Chinese. Replace the placeholders. Mark optional items `N/A` or `use defaults`. Do not include secrets or identifiable records.

每次换数据只填下面这一份，中英文任选。替换尖括号内容，可选项写“不适用”或“沿用默认值”。不要填密钥或可识别个人身份的数据。

## 1. Objective / 任务目标

- Goal / 预测什么：<one prediction per image, slice, volume or other unit>
- Labels / 标签含义与编码：<raw label → class ID → class name; missing label policy>
- Primary metric / 主指标：<metric, averaging method, evaluation unit, min or max>
- Acceptance criteria / 验收条件：<required outputs, checks and any score threshold>

## 2. Data / 数据格式

- Image root / 图像根目录：<path as seen by Linux or WSL>
- Training CSV / 训练清单：<path to fold.csv or unsplit CSV>
- Inference CSV / 无标签推理清单：<path or N/A>
- Columns / 原始列名：<sample_id=..., filepath=..., target=..., fold=..., group_id=...>
- Input / 输入：<file format, shape, channel order, dtype, range, resize and normalization>
- Split / 划分：<existing fold IDs and validation fold; if not split, specify strategy, groups, seed, fold count and new output path>
- Leakage constraints / 防泄漏要求：<which samples must stay together; exclusions or held-out test data>

Paste the actual header and 2–3 anonymized example rows below. Keep the original column names, value formats and relative paths.

在下面粘贴真实表头和 2–3 行脱敏样例，保留原列名、值的格式和相对路径结构。

```csv
<replace with CSV header and sample rows>
```

## 3. Experiment / 实验要求

- Model / 模型：<architecture, pretrained weights, input and output shapes>
- Training / 训练：<loss, augmentation restrictions, optimizer, learning rate, batch size, epochs, seed>
- Validation / 验证：<aggregation, threshold, checkpoint monitor, expected OOF and inference columns>
- Runtime / 运行限制：<device, time budget, allowed downloads, smoke test only or full run>
- Additional permissions / 额外授权：<none by default; list exact protected paths and permitted changes if necessary>

## Example / 示例（仅供参考）

Two-class image classification. `0=normal`, `1=defect`. Use `data/parts/fold.csv` as-is, validate on `B`, and maximize image-level accuracy. Images are 28×28 grayscale PNGs. Run one CPU epoch only. No downloads or extra permissions.

二分类，`0=正常`、`1=缺陷`。直接使用 `data/parts/fold.csv`，用 `B` 折验证，按图像级准确率最大化选择权重。输入为 28×28 灰度 PNG。只跑一个 CPU epoch，不下载资源，不额外授权。

```csv
id,image,label,split
001,images/001.png,0,A
002,images/002.png,1,B
```

Column mapping / 列名映射：`data.columns.sample_id=id data.columns.filepath=image data.columns.target=label data.columns.fold=split`.
