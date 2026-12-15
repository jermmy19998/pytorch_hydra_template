"""Generate a CSV once. Existing assignments are never silently replaced."""

import os
from collections import Counter
from pathlib import Path

import hydra
import rootutils
from omegaconf import DictConfig

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))


from configs import CONFIG_DIR
from source.dataset.io import check_groups, read_rows, write_rows


def generate(rows, n, seed, strategy):
    from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

    values = list(rows.values())
    if any(r.get("fold") not in ("", None) for r in values):
        raise ValueError(
            "Input already has fold assignments; use it directly or select strategy=keep"
        )
    key = "group_id" if any(r.get("group_id") for r in values) else "volume_id"
    groups = [r.get(key) for r in values]
    labels = [str(r.get("target", "")) or str(r.get("volume_target", "")) for r in values]
    if strategy == "auto":
        strategy = ("stratified_" if all(labels) else "") + ("group" if any(groups) else "kfold")
    if "group" in strategy and not all(groups):
        raise ValueError("Group splitting requires group_id or volume_id for each row")
    if "stratified" in strategy and not all(labels):
        raise ValueError("Stratification requires target or volume_target")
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
    splits = splitter.split(values, labels, groups if "group" in strategy else None)
    for fold, (_, indices) in enumerate(splits, 1):
        for i in indices:
            values[i]["fold"] = fold
    check_groups(rows)
    if len({r["fold"] for r in values}) != n:
        raise ValueError("One or more generated folds are empty")


def _source_rows(cfg):
    if cfg.images:
        images = Path(cfg.images).expanduser()
        from torchvision.datasets.folder import IMG_EXTENSIONS

        extensions = (*IMG_EXTENSIONS, ".npy", ".nii", ".nii.gz")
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
        print("Class mapping:", labels or "No labels; fill target before training")
        return {
            i: {
                "sample_id": i,
                "filepath": str(p.resolve()),
                "target": labels.get(p.relative_to(images).parts[0], ""),
            }
            for i, p in enumerate(files)
        }
    from hydra.utils import call as initialize

    pool = initialize(cfg.indexed_dataset, _partial_=True)(cfg.data_dir, train=True, download=True)
    return {i: {"sample_id": i, "target": int(y)} for i, y in enumerate(pool.targets)}


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="gen_fold")
def main(cfg: DictConfig):
    if cfg.input and cfg.images:
        raise ValueError("Choose either input or images")
    if type(cfg.overwrite) is not bool:
        raise ValueError("overwrite must be true or false")
    directory = (
        Path(cfg.input).expanduser().parent if cfg.input else Path(cfg.data_dir).expanduser()
    )
    output = Path(cfg.output).expanduser() if cfg.output else directory / "fold.csv"
    if cfg.input and output.resolve() == Path(cfg.input).expanduser().resolve():
        raise ValueError("Never overwrite the input manifest")
    if output.exists() and not cfg.overwrite:
        raise FileExistsError(f"{output} already exists; set overwrite=true explicitly")
    if cfg.strategy == "keep" and not cfg.input:
        raise ValueError("strategy=keep requires input=CSV")
    originals = {}
    if cfg.input:
        rows = read_rows(
            cfg.input, cfg.columns, require_fold=cfg.strategy == "keep", originals=originals
        )
    else:
        rows = _source_rows(cfg)
    if cfg.strategy == "keep":
        check_groups(rows)
    else:
        generate(rows, cfg.num_folds, cfg.seed, cfg.strategy)
    # Column aliases and resolved paths are for splitting only, not for export.
    for idx, raw in originals.items():
        raw["fold"] = rows[idx]["fold"]
    write_rows(originals or rows, output, overwrite=cfg.overwrite)

    print(
        f"{output}: {len(rows)} samples; counts={dict(Counter(r['fold'] for r in rows.values()))}"
    )


if __name__ == "__main__":
    main()
