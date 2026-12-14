# Task brief

**English** | [简体中文](TASK.zh-CN.md)

Complete only one language version. Give the coding assistant this repository, your selected brief and the [adaptation prompt](docs/PROMPT.md#english). Use `keep defaults` or `N/A` where appropriate. Do not include secrets or identifiable samples.

## 1. What to deliver

- Objective: <what to predict and whether one result represents an image, slice, volume or another unit>
- Labels: <raw value → class ID → class name; missing and excluded values>
- Primary metric: <name, averaging method, evaluation unit, maximize or minimize>
- Required outputs: <checkpoint, OOF, inference file, columns, ordering, other deliverables>
- Acceptance criteria: <what must run, how to verify it and any score threshold>

## 2. Data and splits

- Data root and training CSV: <Linux or WSL paths; how relative paths resolve>
- Unlabeled inference data: <CSV or directory, if applicable>
- Input: <format, shape, channels, dtype, range, resize and normalization>
- Column meanings: <sample ID, path, label, fold, group and other relevant fields>
- Split: <existing fold IDs and which to validate; if requesting new folds, specify strategy, count and seed>
- New split output: write `fold.csv` next to the original CSV. Preserve all data and ordering, appending only `fold` starting at 1.
- Leakage prevention: <groups to keep together, held-out test data and exclusions>

Paste the real CSV header and 2–3 anonymized rows. Preserve column names and value formats.

```csv
<replace with your header and sample rows>
```

## 3. Constraints

- Model and training: <required architecture, weights, augmentation, loss, optimizer, learning rate, batch size, epochs and seed; otherwise keep defaults>
- Evaluation: <aggregation, decision threshold and checkpoint selection>
- Execution budget: <device, time limit, smoke test or full training, permitted downloads>
- Scope: <additional restrictions or explicitly approved exceptions by path; no exceptions by default>

## Example only — not the assignment

Classify 28×28 grayscale PNGs as normal (0) or defective (1). Read `data/parts/fold.csv` without changing it. Validate on fold `B`, maximize image accuracy and run one CPU epoch. Verify one OOF row per validation image. No downloads or extra file permissions.

```csv
id,image,label,split
001,images/001.png,0,A
002,images/002.png,1,B
```

Column mapping: `data.columns.sample_id=id data.columns.filepath=image data.columns.target=label data.columns.fold=split`.
