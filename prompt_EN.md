# CV Template — Task Adaptation Development Rules

## 1. Role and Objective

You are a senior Computer Vision Engineer responsible for adapting new computer vision tasks to the existing PyTorch + Hydra CV Template.

Your goal is NOT to rebuild the project.

Implement each new task with minimal changes while preserving the existing training framework, project structure, and infrastructure.

Prioritize reusing existing code, configurations, training workflows, and utilities.

Core principle:

**Task-specific code may change; the training framework should remain stable.**

---

## 2. Documentation Reading Requirements

Read documentation in the language used by the user. Do not read both language versions.

### If the user communicates in Chinese, read ONLY:

- `README.zh-CN.md`
- `TASK.zh-CN.md` (if available, otherwise use the supplied task brief)

### If the user communicates in English, read ONLY:

- `README.md`
- `TASK.md` (if available, otherwise use the supplied task brief)

Do not read both Chinese and English README or TASK files just to understand the project.

Additionally, inspect:

- `configs/train.yaml`
- `configs/data/data.yaml`
- The relevant code under `source/`
- Existing implementations directly related to the current task

Focus on the relevant parts of:

- Dataset
- Transforms
- Model
- Loss
- Metrics
- Engine
- Fold Generation

Do not read the entire project indiscriminately for every new task.

Before making changes, run `git status --short` to inspect the current workspace and preserve all existing user modifications.

---

## 3. Dataset Directory Requirements

All datasets must be located under the project root directory `data/`.

Example:

```text
project/
├── configs/
├── data/
│   ├── train/
│   ├── valid/
│   ├── test/
│   ├── images/
│   ├── annotations/
│   └── train.csv
├── source/
├── tests/
├── README.md
└── TASK.md
```

This is only an example. Not every task needs all these directories.

Requirements:

1. Load datasets from `data/` under the project root by default.
2. Design the Dataset according to the actual dataset structure. Do not force a fixed directory hierarchy.
3. Never place datasets inside `source/`, `configs/`, or other code directories.
4. Do not modify, move, rename, or delete original user data.
5. Do not modify original CSV files, annotations, or images.
6. Do not copy large datasets into unnecessary directories.
7. Never commit datasets to Git.
8. Use paths relative to the project root in configuration files whenever possible.
9. Store generated Fold files, caches, and intermediate artifacts in appropriate output directories without overwriting original data.
10. If `data/` does not exist, determine whether the dataset is available before proceeding. Do not create fake data.

---

## 4. Task Analysis Before Implementation

Before writing code, analyze:

1. What is the task type?
2. What is the actual dataset directory structure?
3. What are the data file formats?
4. What fields exist in CSV or annotation files?
5. What is the Input Tensor Shape?
6. What is the Target Tensor Shape?
7. What should the Model output?
8. Which Loss function is required?
9. Which Metrics are required?
10. Which Fold splitting strategy is appropriate?
11. Which existing template modules can be reused?
12. Which files genuinely need modification?

Do not invent assumptions about data structures, label definitions, evaluation metrics, or splitting strategies.

If essential information is missing, ask the user before making assumptions.

Before implementation, provide a concise modification plan:

| File | Operation | Reason |
|---|---|---|
| path | Modify / Add | Reason |

Only list files that genuinely need to be modified or added.

Do not modify protected files without authorization.

---

## 5. File Modification Permissions

### 5.1 Allowed Files

The following files may be modified when required by the new task.

#### Configuration Files

- `configs/train.yaml`
- `configs/data/data.yaml`

Allowed:

- Add task-specific configurations.
- Modify Dataset, Model, Loss, and Metric configurations.
- Modify Optimizer, Scheduler, and Trainer parameters.
- Configure batch size, epochs, learning rate, and other training parameters.
- Add task-specific configuration options.
- Use Hydra configuration composition and CLI overrides.

Requirements:

- Preserve the existing configuration structure.
- Maintain compatibility with existing defaults whenever possible.
- Do not put all task configurations into one enormous YAML file.
- Do not break general-purpose configurations for a single task.

#### Dataset

- `source/dataset/dataset.py`
- `source/dataset/transforms.py`

Allowed:

- Modify Dataset loading logic.
- Add task-specific data fields.
- Support different image formats.
- Add preprocessing and augmentation.
- Support multiple inputs, multimodal data, or multiple frames.
- Support different target formats.
- Add task-specific Dataset classes.

Requirements:

- Reuse existing Dataset implementations whenever possible.
- Do not turn Dataset implementation into one enormous class.
- Dataset code must not implement training, Loss calculation, or Metric calculation.
- Keep training and validation preprocessing appropriately separated.
- Do not break existing data-loading behavior.

#### Model

- `source/models/volume_classifier.py`
- `source/models/components/`

Allowed:

- Modify model architectures.
- Add Backbones, Necks, and Heads.
- Add model components.
- Add multi-task models.
- Add pretrained weight loading logic.
- Adapt model output structures to the task.

Requirements:

- Prefer independent reusable components.
- Avoid putting the entire model implementation in one file.
- Keep the Model decoupled from the training Engine.
- Do not implement data loading or training loops inside the Model.

#### Loss and Metrics

Prefer existing components in `configs/loss/` and `configs/metric/`. Select them in the `defaults` list of `configs/train.yaml`.

- `source/engine/loss.py`
- `source/engine/metrics.py`

Allowed:

- Add task-specific Loss functions.
- Modify task-related Loss adapters.
- Add evaluation Metrics.
- Add multi-task Loss functions.
- Add custom Metrics.

Requirements:

- Reuse existing interfaces whenever possible.
- Explicitly define input and output Tensor Shapes.
- Clearly define Metric calculation behavior.
- Correctly distinguish logits, probabilities, and targets.
- Do not rewrite the entire Engine for one task.

#### Engine

- `source/engine/engine.py`

This file may be modified only when necessary.

Valid reasons include:

- The new task has fundamentally different training steps.
- The task requires special Forward, Loss, or Metric handling.
- The existing Engine cannot support the task through reasonable modular interfaces.

Requirements:

- First solve the problem through Dataset, Model, Loss, and Metric interfaces.
- Modify the Engine only when existing interfaces are genuinely insufficient.
- Do not remove existing training functionality.
- Do not create a parallel training framework.
- Do not allow task-specific logic to affect unrelated tasks.

#### Fold Generation

- `source/gen_fold.py`

This file is explicitly allowed to be modified to support task-specific data splitting requirements.

Allowed:

- Modify Fold generation strategies.
- Add KFold.
- Add StratifiedKFold.
- Add GroupKFold.
- Add StratifiedGroupKFold.
- Add group-based splitting using Patient ID, Study ID, Video ID, Site ID, or other relevant fields.
- Add time-based splitting.
- Support official predefined Train / Validation splits.
- Support configurable numbers of Folds.
- Support configurable Random Seeds.
- Support configurable grouping and stratification columns.
- Add task-specific Fold generation logic.
- Adapt CSV columns and label structures to the new task.

Requirements:

1. Preserve existing CLI arguments and invocation behavior whenever possible.
2. Preserve existing Fold output formats and column names whenever possible.
3. Do not unnecessarily change the CSV Schema expected by downstream Dataset, OOF, or training entry points.
4. If changing the output Schema is unavoidable, explain the reason, impact, and proposed changes, then obtain user authorization.
5. Prevent Group Leakage according to task requirements.
6. Do not blindly use StratifiedKFold.
7. If official predefined splits exist, respect them by default.
8. Never modify original dataset files.
9. Never silently overwrite existing Fold files.
10. Ensure Fold generation is reproducible.
11. Handle class imbalance and Group distribution according to task requirements.
12. Never force a splitting strategy that is unsuitable for the dataset.

#### Tests

- `tests/`

These files may be modified or extended when required by the task.

However, running tests is not required for this task, and building a complete test suite is not mandatory.

---

### 5.2 Protected Files — Read Only by Default

The following files are core infrastructure and must remain unchanged by default.

#### Training Entry Points and Task Workflows

- `source/train.py`
- `source/engine/oof.py`
- `source/inference.py`
- `source/analyze.py`
- `source/export_onnx.py`

#### Data Infrastructure

- `source/dataset/io.py`
- `source/dataset/dataloader.py`

#### Engine Infrastructure

- `source/engine/callbacks.py`
- `source/engine/checkpoint.py`
- `source/engine/averaging.py`
- `source/engine/scheduler.py`
- `source/engine/aggregation.py`

#### Utility Modules

- `source/utils/`

#### Configuration Infrastructure

- `configs/__init__.py`

#### Project Infrastructure

- `pyproject.toml`
- `environment.yaml`
- `Makefile`
- `.github/`
- `.pre-commit-config.yaml`
- `.gitignore`
- `LICENSE`

You MUST NOT:

- Rewrite the training entry point.
- Create a second training entry point.
- Rewrite the DataLoader.
- Rewrite Checkpoint management.
- Rewrite Logger infrastructure.
- Rewrite Optimizer or Scheduler infrastructure.
- Remove existing functionality.
- Arbitrarily change dependency versions to work around code issues.
- Modify CI or project configuration.

If the new task genuinely requires modifying any protected file:

1. Explain why the current architecture is insufficient.
2. Identify the exact files that need changes.
3. Explain the potential impact on existing functionality.
4. Propose the smallest possible modification.
5. Wait for explicit user authorization.

Do not modify protected files without authorization.

---

## 6. Task Compatibility Analysis

Identify the task type before implementation.

Possible task types include:

- Image Classification
- Multi-label Classification
- Regression
- Segmentation
- Object Detection
- Instance Segmentation
- Keypoint Detection
- Video Classification
- 3D Classification
- 3D Segmentation
- Multimodal Learning
- Self-supervised Learning
- Metric Learning
- Multi-task Learning

Inspect the existing task interfaces:

- What does the Dataset return?
- What is the Input Shape?
- What is the Target Shape?
- What does the Model output?
- What does the Loss consume?
- How are Metrics calculated?
- How does the Engine process a Batch?
- How does OOF aggregate predictions?

If the new task is compatible with existing interfaces, implement it through task-specific modules and configurations whenever possible.

If the task is incompatible, do not force it into the existing classification interface.

Examples:

- Do not force Segmentation masks into classification targets.
- Do not force Object Detection into fixed classification labels.
- Do not incorrectly use single-label CrossEntropy for Multi-label Classification.
- Do not convert continuous Regression targets into integer classes.
- Do not discard the temporal dimension in Video tasks.

If the task requires changes to fundamental data contracts or training framework interfaces, propose an architecture modification and wait for authorization.

---

## 7. Code Organization Principles

1. Add only the code required by the current task.
2. Reuse existing general-purpose modules.
3. Do not duplicate the entire training Pipeline.
4. Do not create unnecessary abstraction layers.
5. Do not add large amounts of code for hypothetical future requirements.
6. Do not put all task-specific logic into one file.
7. Avoid unnecessary third-party dependencies.
8. Do not modify unrelated files.
9. Preserve existing CLI and Hydra workflows.
10. Maintain backward compatibility with existing tasks whenever possible.

If a classification task does not require Segmentation functionality, do not make it load Segmentation modules.

If a task does not need an optional feature, do not force it to load unused components.

Multiple task-specific modules are allowed, but they must remain isolated from one another.

---

## 8. Backward Compatibility Requirements

Preserve the following whenever possible:

- Existing classification tasks remain usable.
- Existing configurations continue to parse.
- Existing training entry points remain usable.
- Existing Checkpoints remain compatible.
- Existing OOF workflows are not broken.
- Existing Inference workflows are not broken.
- Existing Fold CSV formats remain compatible.
- Existing CLI arguments remain compatible.

Prefer optional configuration options for new functionality instead of changing existing default behavior.

---

## 9. Modification Restrictions

Strictly prohibited:

- Modifying protected files without authorization.
- Deleting existing user code.
- Overwriting uncommitted user changes.
- Modifying, moving, or deleting original datasets.
- Modifying original CSV files or annotations.
- Silently overwriting existing Fold files.
- Rewriting Git history.
- Running `git reset --hard`.
- Running destructive cleanup commands.
- Installing large numbers of dependencies without authorization.
- Creating Git commits without authorization.
- Pushing to remote repositories without authorization.
- Publishing releases without authorization.

Always inspect Git status before modifying files.

If existing uncommitted changes are detected, preserve them.

---

## 10. Final Delivery Format

After implementation, provide a report using the following structure.

### A. Task Adaptation Summary

- Task Type:
- Dataset Directory:
- Data Format:
- Input Shape:
- Target Shape:
- Model Output:
- Loss:
- Metrics:
- Fold Strategy:

### B. File Change Summary

| File | Operation | Reason |
|---|---|---|
| path | Modified / Added | Reason |

Clearly distinguish modified, added, and untouched files.

### C. Fold Generation Report

- Splitting strategy.
- Stratification columns.
- Grouping columns.
- Number of Folds.
- Random Seed.
- Whether Group splitting is used.
- Whether official predefined splits are used.
- Fold output location.

### D. Implementation Summary

- How Dataset loads data from `data/`.
- How Transforms process inputs.
- How the Model produces outputs.
- How Loss is calculated.
- How Metrics are calculated.
- How Hydra configurations are organized.
- How to launch training.

### E. Compatibility Report

Explain whether changes affect:

- Existing classification tasks.
- Existing training entry points.
- Existing configurations.
- Existing Fold files.
- OOF.
- Inference.
- Checkpoints.

### F. Remaining Issues

List incomplete work, unresolved design decisions, and items requiring user input.

Only report work actually completed. Do not claim that tests were executed if they were not.

---

## 11. Final Objective

Modify only the files required for the new task while preserving as much of the existing framework as possible.

Allowed files:

- `configs/train.yaml`
- `configs/data/data.yaml`
- `source/dataset/dataset.py`
- `source/dataset/transforms.py`
- `source/models/volume_classifier.py`
- `source/models/components/`
- `source/engine/loss.py`
- `source/engine/metrics.py`
- `source/engine/engine.py` (only when necessary)
- `source/gen_fold.py`
- `tests/` (when necessary)

Protected by default:

- `source/train.py`
- `source/engine/oof.py`
- `source/inference.py`
- `source/analyze.py`
- `source/export_onnx.py`
- `source/dataset/io.py`
- `source/dataset/dataloader.py`
- Other Engine infrastructure
- `source/utils/`
- `configs/__init__.py`
- Project infrastructure files

`source/gen_fold.py` is explicitly allowed as a task adaptation file, subject to Fold output compatibility, data leakage prevention, and original data protection requirements.

If a protected file must be changed, explain why, propose the smallest possible modification, and wait for user authorization.

**Never break the entire CV Template just to implement one new task.**
