"""Native CSV datasets, sampling and fold integrity."""

import pytest
import torch
from torch.utils.data import DataLoader

from source.dataset.dataloader import build_loader, build_loaders, set_loader_epoch
from source.dataset.dataset import build_datasets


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
        assert split.metadata["fold"] == fold
    assert seen == set(range(32))


@pytest.mark.parametrize("fold", [-1, 5, "missing", "00"])
def test_invalid_fold(cfg_train, fold):
    with pytest.raises(ValueError, match="fold"):
        build_datasets(cfg_train.data, fold)


def test_seeded_sampler_and_split(cfg_train):
    split = build_datasets(cfg_train.data, 2)

    def make(seed):
        return build_loaders(cfg_train.data, split, seed=seed)

    left, valid = make(42)
    right, _ = make(42)
    other, _ = make(0)
    assert list(valid.sampler) == list(range(len(split.valid)))
    order = list(left.sampler)
    assert sorted(order) == list(range(len(split.train)))
    assert order == list(right.sampler)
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
    from source.dataset.io import resolve_folds

    path = tiny_mnist / "fold.csv"
    path.write_text("sample_id,fold\n7,valid\n12,train\n2,valid\n9,train\n")
    cfg_train.fold = "valid"
    assert resolve_folds(cfg_train) == ["valid"]
    split = build_datasets(cfg_train.data, "valid")
    assert split.train.indices == [12, 9]
    assert split.valid.indices == [7, 2]
    _, y = next(iter(build_loader(split.valid, cfg_train.data)))
    assert y.tolist() == [7, 2]


def test_csv_identity_and_fingerprint(cfg_train, tiny_mnist):
    path = tiny_mnist / "fold.csv"
    data = cfg_train.data
    original = build_datasets(data, 0)
    path.write_text(path.read_text().replace("0,2\n", "0,3\n", 1))
    changed = build_datasets(data, 0)
    assert original.valid.indices == changed.valid.indices
    assert original.metadata["fold_sha256"] != changed.metadata["fold_sha256"]
    assert original.metadata != changed.metadata


@pytest.mark.parametrize("flip,axis", [(0, -1), (1, -2)])
def test_split_transforms(cfg_train, flip, axis):

    data = cfg_train.data
    data.transforms.train.transforms[flip].p = 1.0
    split = build_datasets(data, 0)
    pool = split.train.dataset
    x, y = pool[split.train.indices[0]]
    images, labels = next(iter(DataLoader(split.train, batch_size=1)))
    assert torch.equal(images[0], x.flip(axis)) and labels[0].item() == y
    x, y = pool[split.valid.indices[0]]
    _, valid = build_loaders(data, split)
    for loader in (valid, build_loader(split.valid, data)):
        images, labels = next(iter(loader))
        assert torch.equal(images[0], x) and labels[0].item() == y


def test_custom_valid_transform_reaches_oof(cfg_train):

    data = cfg_train.data
    from omegaconf import OmegaConf

    data.transforms.valid = OmegaConf.create(
        {"_target_": "torchvision.transforms.v2.RandomHorizontalFlip", "p": 1.0}
    )
    split = build_datasets(data, 0)
    x, _ = split.valid.dataset[split.valid.indices[0]]
    images, _ = next(iter(build_loader(split.valid, data)))
    assert torch.equal(images[0], x.flip(-1))
    assert torch.equal(split.train[0][0], split.train.dataset[split.train.indices[0]][0])


def test_relative_csv_paths_without_sample_ids(cfg_train, tmp_path):
    from PIL import Image

    for name, value in [("a", 0), ("b", 255)]:
        Image.new("L", (8, 8), value).save(tmp_path / f"{name}.png")
    path = tmp_path / "fold.csv"
    path.write_text("filepath,fold,target\na.png,train,0\nb.png,valid,1\n")
    cfg_train.data.fold_csv = str(path)
    split = build_datasets(cfg_train.data, "valid")
    x, y = split.train[0]
    z, label = split.valid[0]
    assert y == 0 and label == 1
    assert x.shape == z.shape == (1, 28, 28)
    assert x.max() < z.min()
    assert split.valid.records[0]["filepath"] == str(tmp_path / "b.png")
