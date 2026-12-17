"""Native CSV datasets, sampling and fold integrity."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from source.dataset.dataloader import build_loader, build_loaders, set_loader_epoch
from source.dataset.dataset import build_datasets
from source.dataset.transforms import train_transform, valid_transform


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
    cfg_train.training.fold = "valid"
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
    x = torch.from_numpy(np.array(x))[None].float() / 255
    images, labels = next(iter(DataLoader(split.train, batch_size=1)))
    assert torch.equal(images[0], x.flip(axis)) and labels[0].item() == y
    x, y = pool[split.valid.indices[0]]
    x = torch.from_numpy(np.array(x))[None].float() / 255
    _, valid = build_loaders(data, split)
    for loader in (valid, build_loader(split.valid, data)):
        images, labels = next(iter(loader))
        assert torch.equal(images[0], x) and labels[0].item() == y


def test_custom_valid_transform_reaches_oof(cfg_train):
    data = cfg_train.data
    original = build_datasets(data, 0)
    data.transforms.valid.transforms.insert(
        0, {"_target_": "albumentations.HorizontalFlip", "p": 1.0}
    )
    split = build_datasets(data, 0)
    images, _ = next(iter(build_loader(split.valid, data)))
    assert torch.equal(images[0], original.valid[0][0].flip(-1))
    assert torch.equal(split.train[0][0], original.train[0][0])


def test_relative_csv_paths_without_sample_ids(cfg_train, tmp_path):
    from PIL import Image

    for name, value in [("a", 0), ("b", 255)]:
        Image.new("L", (8, 8), value).save(tmp_path / f"{name}.png")
    path = tmp_path / "fold.csv"
    path.write_text("filepath,fold,target\na.png,train,0\nb.png,valid,1\n")
    cfg_train.data.fold_csv = str(path)
    cfg_train.data.indexed_dataset = None
    split = build_datasets(cfg_train.data, "valid")
    x, y = split.train[0]
    z, label = split.valid[0]
    assert y == 0 and label == 1
    assert x.shape == z.shape == (1, 28, 28)
    assert torch.allclose(x, torch.zeros_like(x))
    assert torch.allclose(z, torch.ones_like(z))
    assert split.valid.records[0]["filepath"] == str(tmp_path / "b.png")


def test_numpy_input_accepts_only_2d_images(cfg_train, tmp_path):
    path = tmp_path / "image.npy"
    np.save(path, np.full((6, 8), 255, dtype=np.uint8))
    rows = {i: {"sample_id": i, "filepath": str(path), "fold": i, "target": i} for i in (0, 1)}
    valid = build_datasets(cfg_train.data, 0, rows).valid
    image, _ = valid[0]
    torch.testing.assert_close(image, torch.ones(1, 28, 28))
    np.save(path, np.zeros((3, 6, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="2D array"):
        valid[0]


def test_image_only_transform_preserves_label(cfg_train):
    cfg_train.transforms.valid.transforms.insert(
        0, {"_target_": "albumentations.InvertImg", "p": 1.0}
    )
    valid = build_datasets(cfg_train.data, 0).valid
    image, target = valid[0]
    assert image.shape == (1, 28, 28)
    assert target == valid.indices[0] % 10


def test_evaluation_keeps_partial_batch(cfg_train):
    from omegaconf import open_dict

    data = cfg_train.data
    data.batch_size = 4
    with open_dict(data.loader):
        data.loader.drop_last = True
    assert [len(batch) for batch in build_loader(range(7), data, train=True)] == [4]
    assert [len(batch) for batch in build_loader(range(7), data)] == [4, 3]


def test_explicit_drop_last_and_dense_class_count(cfg_train, tmp_path):
    import json

    from omegaconf import open_dict

    from source.dataset.io import freeze_manifest, resolve_folds

    with open_dict(cfg_train.data.loader):
        cfg_train.data.loader.drop_last = False
    cfg_train.training.batch_size = 4
    assert [len(batch) for batch in build_loader(range(5), cfg_train.data, train=True)] == [4, 1]
    rows = {
        0: {"sample_id": 0, "target": 0, "fold": "train"},
        1: {"sample_id": 1, "target": 1, "fold": "valid"},
    }
    cfg_train.training.fold = "all"
    assert resolve_folds(cfg_train, rows) == ["valid"]
    cfg_train.model = {"output_size": 2}
    freeze_manifest(cfg_train, rows, ["valid"], tmp_path)
    assert json.loads((tmp_path / "evaluation.json").read_text())["num_classes"] == 2


def test_grayscale_scaling(cfg_train):
    cfg_train.data.image_size = [1, 3]
    transform = valid_transform(cfg_train.transforms)
    pixels = np.array([[0, 127, 255]], dtype=np.uint8)
    expected = torch.tensor([[[0.0, 127 / 255, 1.0]]])
    torch.testing.assert_close(transform(image=pixels)["image"], expected)
    values = np.array([[-1.5, 0, 255]], dtype=np.float32)
    torch.testing.assert_close(transform(image=values)["image"], torch.from_numpy(values)[None])


@pytest.mark.parametrize("channels", [1, 3])
def test_albumentations_shared_geometry(cfg_train, channels):
    cfg_train.data.image_size = [5, 7]
    cfg_train.transforms.train.transforms[0].p = 1.0
    transform = train_transform(cfg_train.transforms)
    image = np.arange(5 * 7 * channels, dtype=np.float32).reshape(5, 7, channels)
    expected = torch.from_numpy(image).permute(2, 0, 1).flip(-1)
    torch.testing.assert_close(transform(image=image)["image"], expected)


@pytest.mark.parametrize("workers", [0, 2])
def test_augmentation_reproducibility(cfg_train, workers):
    from accelerate.utils import set_seed

    data = cfg_train.data
    data.num_workers = workers
    for op in data.transforms.train.transforms[:2]:
        op.p = 0.5

    def batches(seed):
        set_seed(seed)
        dataset = build_datasets(data, 0).train
        loader = build_loader(dataset, data, seed=seed)
        return torch.cat([x for x, _ in loader])

    first = batches(42)
    assert torch.equal(first, batches(42))
    assert not torch.equal(first, batches(43))
