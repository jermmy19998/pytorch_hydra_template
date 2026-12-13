"""Generate a CSV once. Existing assignments are never silently replaced."""

import argparse
import os
from collections import Counter
from pathlib import Path

import rootutils

if (Path(__file__).resolve().parents[1] / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
else:
    os.environ.setdefault("PROJECT_ROOT", str(Path.cwd()))


def generate(rows, n, start, seed, strategy):
    import numpy as np
    from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

    from source.dataset.components.manifest import check_groups

    values = list(rows.values())
    if any(r.get("fold") not in ("", None) for r in values):
        raise ValueError(
            "Input already has fold assignments; use it directly or select --strategy keep"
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
    if start < 0 or not 2 <= n <= len(values):
        raise ValueError("Expected start >= 0 and 2 <= n_splits <= sample count")
    cls = {
        "kfold": KFold,
        "stratified_kfold": StratifiedKFold,
        "group": GroupKFold,
        "stratified_group": StratifiedGroupKFold,
    }[strategy]
    splitter = cls(n_splits=n, shuffle=True, random_state=seed)
    for fold, (_, indices) in enumerate(
        splitter.split(np.arange(len(rows)), labels, groups if "group" in strategy else None),
        start,
    ):
        for i in indices:
            values[i]["fold"] = fold
    check_groups(rows)
    if len({r["fold"] for r in values}) != n:
        raise ValueError("One or more generated folds are empty")


def main():
    from source.dataset.components.manifest import check_groups, read_rows, write_rows

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--input",
        type=Path,
        help="CSV with sample_id or filepath; relative paths use the CSV directory",
    )
    inputs.add_argument(
        "--images",
        type=Path,
        help="Flat images or class folders; the first directory is the class name",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="MNIST directory when no input is supplied",
    )
    parser.add_argument("--output", type=Path, help="Default: DATA_DIR/fold.csv")
    parser.add_argument(
        "--column",
        action="append",
        default=[],
        metavar="FIELD=HEADER",
        help="Repeat to map sample_id, filepath, target, fold, volume_id, group_id or slice_id",
    )
    parser.add_argument(
        "--strategy",
        choices=["auto", "keep", "kfold", "stratified_kfold", "group", "stratified_group"],
        default="auto",
        help="Use keep for an already split CSV; use kfold or group for regression",
    )
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.output or args.data_dir / "fold.csv"
    if args.input and output.resolve() == args.input.resolve():
        parser.error("Never overwrite the input manifest")
    if output.exists() and not args.overwrite:
        parser.error(f"{output} already exists; pass --overwrite explicitly")
    if args.strategy == "keep" and not args.input:
        parser.error("keep requires --input")
    if args.input:
        rows = read_rows(
            args.input,
            dict(pair.split("=", 1) for pair in args.column),
            require_fold=args.strategy == "keep",
        )
    elif args.images:
        from torchvision.datasets.folder import IMG_EXTENSIONS

        files = sorted(
            p
            for p in args.images.rglob("*")
            if p.is_file()
            and p.name.lower().endswith((*IMG_EXTENSIONS, ".npy", ".nii", ".nii.gz"))
        )
        if not files:
            parser.error("No supported images found")
        classes = {p.relative_to(args.images).parts[0] for p in files if p.parent != args.images}
        if classes and any(p.parent == args.images for p in files):
            parser.error("Do not mix flat images and class directories; supply --input instead")
        labels = {name: i for i, name in enumerate(sorted(classes))}
        print("Class mapping:", labels or "No labels; fill target before training")
        rows = {
            i: {
                "sample_id": i,
                "filepath": str(p.resolve()),
                "target": labels.get(p.relative_to(args.images).parts[0], ""),
            }
            for i, p in enumerate(files)
        }
    else:
        from torchvision.datasets import MNIST

        pool = MNIST(args.data_dir, train=True, download=True)
        rows = {i: {"sample_id": i, "target": int(y)} for i, y in enumerate(pool.targets)}
    if args.strategy == "keep":
        check_groups(rows)
    else:
        generate(rows, args.num_folds, args.start, args.seed, args.strategy)
    write_rows(rows, output, overwrite=args.overwrite)

    print(
        f"{output}: {len(rows)} samples; counts={dict(Counter(r['fold'] for r in rows.values()))}"
    )


if __name__ == "__main__":
    main()
