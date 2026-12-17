"""Generate a CSV once. Existing assignments are never silently replaced."""

import logging
import os
import sys
from collections import Counter
from pathlib import Path

import hydra
from omegaconf import DictConfig

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs import CONFIG_DIR, EXECUTION_WHITELIST, instantiate
from source.dataset.io import check_groups, read_rows, same_file, sort_key, write_rows

log = logging.getLogger(__name__)


def _split_fields(rows, strategy):
    key = "group_id" if any(r.get("group_id") not in (None, "") for r in rows) else "volume_id"
    groups, labels = [], []
    for row in rows:
        group = row.get(key)
        label = row.get("target")
        if label in (None, ""):
            label = row.get("volume_target")
        groups.append("" if group is None else str(group))
        labels.append("" if label is None else str(label))
    if strategy == "auto":
        strategy = ("stratified_" if all(labels) else "") + ("group" if any(groups) else "kfold")
    if "group" in strategy and not all(groups):
        raise ValueError("Group splitting requires group_id or volume_id for each row")
    if "stratified" in strategy and not all(labels):
        raise ValueError("Stratification requires target or volume_target")
    return labels, groups, strategy


def generate(rows, n, seed, strategy):
    from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

    values = list(rows.values())
    if any(r.get("fold") not in ("", None) for r in values):
        raise ValueError(
            "Input already has fold assignments; use it directly or select strategy=keep"
        )
    labels, groups, strategy = _split_fields(values, strategy)
    if type(n) is not int or not 2 <= n <= len(values):
        raise ValueError("Expected 2 <= num_folds <= sample count")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    splitters = {
        "kfold": KFold,
        "stratified_kfold": StratifiedKFold,
        "group": GroupKFold,
        "stratified_group": StratifiedGroupKFold,
    }
    if strategy not in splitters:
        raise ValueError(f"Unknown strategy: {strategy}")
    splitter = splitters[strategy](n_splits=n, shuffle=True, random_state=seed)
    log.info(
        "Splitting %d samples | strategy=%s | folds=%d | seed=%d", len(values), strategy, n, seed
    )
    splits = splitter.split(values, labels, groups if "group" in strategy else None)
    for fold, (_, indices) in enumerate(splits, 1):
        for i in indices:
            values[i]["fold"] = fold
    check_groups(rows)
    if len({r["fold"] for r in values}) != n:
        raise ValueError("One or more generated folds are empty")


def _source_rows(config):
    if config.images:
        images = Path(config.images).expanduser()
        from torchvision.datasets.folder import IMG_EXTENSIONS

        extensions = (*IMG_EXTENSIONS, ".npy")
        files = sorted(
            p for p in images.rglob("*") if p.is_file() and p.name.lower().endswith(extensions)
        )
        if not files:
            raise ValueError("No supported images found")
        classes = {p.relative_to(images).parts[0] for p in files if p.parent != images}
        if classes and any(p.parent == images for p in files):
            raise ValueError(
                "Do not mix flat images and class directories; supply input=CSV instead"
            )
        labels = {name: i for i, name in enumerate(sorted(classes))}
        if labels:
            log.info("Class mapping: %s", labels)
        else:
            log.warning("No labels found. Fill target before training.")
        return {
            i: {
                "sample_id": i,
                "filepath": str(p.resolve()),
                "target": labels.get(p.relative_to(images).parts[0], ""),
            }
            for i, p in enumerate(files)
        }
    if not config.get("indexed_dataset"):
        raise ValueError("Provide input or images, or configure indexed_dataset")
    pool = instantiate(config.indexed_dataset, _partial_=True)(
        config.data_dir, train=True, download=True
    )
    return {i: {"sample_id": i, "target": int(y)} for i, y in enumerate(pool.targets)}


@hydra.main(
    config_path=str(CONFIG_DIR), config_name="gen_fold", execution_whitelist=EXECUTION_WHITELIST
)
def main(config: DictConfig):
    if config.input and config.images:
        raise ValueError("Choose either input or images")
    if type(config.overwrite) is not bool:
        raise ValueError("overwrite must be true or false")
    directory = (
        Path(config.input).expanduser().parent
        if config.input
        else Path(config.data_dir).expanduser()
    )
    output = Path(config.output).expanduser() if config.output else directory / "fold.csv"
    if config.input and same_file(output, config.input):
        raise ValueError("Never overwrite the input manifest")
    if output.exists() and not config.overwrite:
        raise FileExistsError(f"{output} already exists; set overwrite=true explicitly")
    if config.strategy == "keep" and not config.input:
        raise ValueError("strategy=keep requires input=CSV")
    log.info("Reading samples from %s", config.input or config.images or config.data_dir)
    originals = {}
    if config.input:
        rows = read_rows(
            config.input,
            config.columns,
            require_fold=config.strategy == "keep",
            originals=originals,
        )
    else:
        rows = _source_rows(config)
    if config.strategy == "keep":
        check_groups(rows)
        log.info("Keeping existing fold assignments")
    else:
        generate(rows, config.num_folds, config.seed, config.strategy)
        fold_column = config.columns.get("fold") or "fold"
        for idx, raw in originals.items():
            raw[fold_column] = rows[idx]["fold"]
    if originals and directory.resolve() != output.parent.resolve():
        column = config.columns.get("filepath") or "filepath"
        for idx, raw in originals.items():
            if raw.get(column) and not Path(raw[column]).is_absolute():
                raw[column] = os.path.relpath(rows[idx]["filepath"], output.parent)
    write_rows(originals or rows, output, overwrite=config.overwrite)

    counts = Counter(row["fold"] for row in rows.values())
    log.info(
        "Saved %s | %d samples | counts=%s",
        output,
        len(rows),
        {fold: counts[fold] for fold in sorted(counts, key=sort_key)},
    )


if __name__ == "__main__":
    main()
