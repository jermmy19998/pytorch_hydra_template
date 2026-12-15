"""Read and validate classification manifests without importing the training stack."""

import csv
import hashlib
import io
import json
from pathlib import Path

from omegaconf import ListConfig, OmegaConf


def identifier(value):
    text = str(value)
    if not text.strip():
        raise ValueError("Empty identifier")
    return int(text) if text.isdecimal() and str(int(text)) == text else text


def fold_id(value):
    if type(value) not in (int, str) or any(c in str(value) for c in "/\\\0"):
        raise ValueError(f"Invalid fold: {value!r}")
    return identifier(value)


def sort_key(value):
    return (isinstance(value, str), value)


def read_rows(path, columns=None, *, require_fold=True, root=None, originals=None):
    path = Path(path).expanduser()
    base = Path(root).expanduser() if root else path.parent
    aliases = {v: k for k, v in (columns or {}).items() if v}
    if len(aliases) != sum(bool(v) for v in (columns or {}).values()):
        raise ValueError("Duplicate CSV column mapping")
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        names = [aliases.get(k, k) for k in fields]
        if len(set(names)) != len(fields):
            raise ValueError(f"Invalid or duplicate CSV columns: {fields}")
        for raw in reader:
            if None in raw or None in raw.values():
                raise ValueError(f"Invalid CSV row {reader.line_num}")
            row = dict(zip(names, raw.values(), strict=True))
            idx = identifier(row.get("sample_id") or row.get("filepath", ""))
            if idx in rows:
                raise ValueError(f"Duplicate sample_id: {idx}")
            row["sample_id"] = idx
            if row.get("filepath"):
                row["filepath"] = str((base / row["filepath"]).resolve())
            if row.get("fold"):
                row["fold"] = fold_id(row["fold"])
            elif require_fold:
                raise ValueError(f"Missing fold for {idx}")
            if originals is not None:
                originals[idx] = raw
            rows[idx] = row
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def check_groups(rows):
    for key in ("group_id", "volume_id"):
        seen = {}
        for row in rows.values():
            group = row.get(key)
            if group not in (None, "") and seen.setdefault(group, row["fold"]) != row["fold"]:
                raise ValueError(f"Data leakage: {key} {group} crosses folds")


def resolve_csv(data):
    value = data.get("fold_csv", "auto")
    if value == "auto":
        return Path(data["data_dir"]).expanduser() / "fold.csv"
    if not value:
        raise FileNotFoundError("Set data.fold_csv or run gen_fold first")
    return Path(value).expanduser()


def training_rows(data):
    path = resolve_csv(data)
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run gen_fold first")
    rows = read_rows(path, data.get("columns"), root=data.get("image_root"))
    check_groups(rows)
    return rows


def resolve_folds(cfg, rows=None):
    if rows is None:
        rows = training_rows(cfg.data)
    available = {r["fold"] for r in rows.values()}
    if cfg.fold == "all":
        return sorted(available, key=sort_key)
    selected = cfg.fold if isinstance(cfg.fold, (list, ListConfig)) else [cfg.fold]
    folds = [fold_id(f) for f in selected]
    if not folds or len(folds) != len(set(folds)) or not available.issuperset(folds):
        raise ValueError(f"Invalid or duplicate folds: {folds}")
    return folds


def _write(stream, rows, columns):
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def csv_bytes(rows):
    stream = io.StringIO()
    _write(stream, rows.values(), list(next(iter(rows.values()))))
    return stream.getvalue().encode()


def write_rows(rows, path, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb" if overwrite else "xb") as stream:
        stream.write(csv_bytes(rows))


def write_table(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0])
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        _write(stream, rows, columns)


def digest(rows):
    return hashlib.sha256(csv_bytes(rows)).hexdigest()


def fingerprint(rows, manifest_hash):
    """Optionally include each distinct manifest file once per run."""
    checksum = hashlib.sha256(bytes.fromhex(manifest_hash))
    for path in dict.fromkeys(r.get("filepath") for r in rows.values()):
        if not path:
            raise ValueError("hash_files=true requires a filepath for each sample")
        with open(path, "rb") as stream:
            checksum.update(hashlib.file_digest(stream, "sha256").digest())
    return checksum.hexdigest()


def read_evaluation(root, *, required=False):
    path = root / "evaluation.json"
    if not required and not path.exists():
        return {}, {}
    settings = json.loads(path.read_text(encoding="utf-8"))
    if settings.get("task") != "classification":
        raise ValueError("Expected a classification run")
    rows = read_rows(root / "fold.csv")
    if digest(rows) != settings["fold_sha256"]:
        raise ValueError("fold.csv changed after training")
    return settings, rows


def freeze_manifest(cfg, rows, folds, root):
    """Record the same canonical assignments and evaluation policy for all fold jobs."""
    folders = [root, *(root / f"fold_{fold}" for fold in folds)]
    original = resolve_csv(cfg.data).resolve()
    if any(original == (folder / "fold.csv").resolve() for folder in folders):
        raise ValueError("Choose a run directory separate from the input CSV")
    table = csv_bytes(rows)
    size = cfg.data.image_size

    settings = {
        "task": "classification",
        "num_classes": cfg.model.get("num_classes", cfg.num_classes),
        "transforms": OmegaConf.to_container(cfg.data.transforms, resolve=True),
        "aggregation": cfg.aggregation,
        "top_k": cfg.top_k,
        "fold_sha256": hashlib.sha256(table).hexdigest(),
        "input_type": cfg.data.input_type,
        "image_size": list(size) if hasattr(size, "__iter__") else size,
    }
    metadata = json.dumps(settings, indent=2) + "\n"
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "fold.csv").write_bytes(table)
        (folder / "evaluation.json").write_text(metadata, encoding="utf-8")
    return settings["fold_sha256"]


def write_predictions(path, ids, probabilities, *, fold=None, targets=None):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if (
        probabilities.ndim != 2
        or probabilities.size(1) < 2
        or not torch.isfinite(probabilities).all()
    ):
        raise ValueError("Expected finite predictions")
    if len(ids) != len(probabilities) or (targets is not None and len(targets) != len(ids)):
        raise ValueError("Sample IDs, probabilities and targets must have equal lengths")
    columns = ["sample_id"]
    if targets is not None:
        columns.extend(["fold", "target"])
    columns.append("prediction")
    columns.extend(f"prob_{i}" for i in range(probabilities.size(1)))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for i, probs in enumerate(probabilities.tolist()):
            meta = (
                [fold, int(targets[i]) if str(targets[i]) else ""] if targets is not None else []
            )
            writer.writerow([ids[i], *meta, probs.index(max(probs)), *probs])


def write_volumes(path, volumes):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        n = len(next(iter(volumes.values()))["probs"])
        fields = ("fold", "target", "prediction", "num_slices")
        writer.writerow(["volume_id", *fields, *(f"prob_{i}" for i in range(n))])
        for key, row in volumes.items():
            writer.writerow([key, *(row[field] for field in fields), *row["probs"]])
