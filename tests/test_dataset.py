"""Native CSV datasets, sampling and fold integrity."""

import pytest
import torch
from torch.utils.data import DataLoader

from source.dataset.dataset import build_datasets
from source.dataset.loader import build_loaders
from source.utils.seed import set_loader_epoch


@pytest.mark.parametrize("batch_size", [4, 8])
def test_native_loader(cfg_train, batch_size):
    data = cfg_train.data
    data.batch_size = batch_size
    split = build_datasets(data, 0)
    train, valid = build_loaders(data, split)
    assert isinstance(train, DataLoader) and isinstance(valid, DataLoader)
    x, y = next(iter(train))
    assert len(x) == len(y) == batch_size
    assert x.dtype == torch.float32 and y.dtype == torch.int64
    assert len(split.train) + len(split.valid) == 32


def test_csv_folds(cfg_train):
    seen = set()
    for fold in range(5):
        split = build_datasets(cfg_train.data, fold)
        train, val = set(split.train.indices), set(split.valid.indices)
        assert not train & val and not seen & val
        assert train | val == set(range(32))
        assert all(r["fold"] == fold for r in split.valid.records)
        seen.update(val)
        assert split.state_dict()["fold"] == fold
    assert seen == set(range(32))


@pytest.mark.parametrize("fold", [-1, 5, "missing", "00"])
def test_invalid_fold(cfg_train, fold):
    with pytest.raises(ValueError, match="fold"):
        build_datasets(cfg_train.data, fold)


def test_seeded_sampler_and_split(cfg_train):
    split = build_datasets(cfg_train.data, 2)

    def make(seed, rank):
        data = cfg_train.data.copy()
        data.seed = seed
        return build_loaders(data, split, rank=rank, world_size=2)

    left, val0 = make(42, 0)
    right, val1 = make(42, 1)
    other, _ = make(0, 0)
    assert set(val0.sampler).isdisjoint(val1.sampler)
    assert set(val0.sampler) | set(val1.sampler) == set(range(len(split.valid)))
    assert left.generator.initial_seed() != right.generator.initial_seed()
    order = list(left.sampler)
    assert not set(order).intersection(right.sampler)
    assert order != list(other.sampler)
    set_loader_epoch(left, 1)
    assert order != list(left.sampler)


def test_no_fallback_without_csv(cfg_train, tiny_mnist):
    original = (tiny_mnist / "fold.csv").read_bytes()
    cfg_train.data.fold_csv = str(tiny_mnist / "missing.csv")
    with pytest.raises(FileNotFoundError, match="gen_fold"):
        build_datasets(cfg_train.data, 0)
    assert (tiny_mnist / "fold.csv").read_bytes() == original


def test_named_holdout_matches_manifest(cfg_train, tiny_mnist):
    from source.dataset.components.folds import selected_folds
    from source.dataset.loader import oof_loader

    path = tiny_mnist / "fold.csv"
    path.write_text("sample_id,fold\n7,valid\n12,train\n2,valid\n9,train\n")
    cfg_train.fold = "valid"
    assert selected_folds(cfg_train) == ["valid"]
    split = build_datasets(cfg_train.data, "valid")
    assert split.train.indices == [12, 9]
    assert split.valid.indices == [7, 2]
    _, y = next(iter(oof_loader(cfg_train.data, split, 2)))
    assert y.tolist() == [7, 2]


def test_csv_identity_and_fingerprint(cfg_train, tiny_mnist):
    path = tiny_mnist / "fold.csv"
    data = cfg_train.data
    original = build_datasets(data, 0)
    path.write_text(path.read_text().replace("0,2\n", "0,3\n", 1))
    changed = build_datasets(data, 0)
    assert original.valid.indices == changed.valid.indices
    assert original.fingerprint() != changed.fingerprint()
    assert original.state_dict() != changed.state_dict()
