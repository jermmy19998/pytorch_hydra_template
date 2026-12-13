from pathlib import Path

import pytest
import torch

from source.dataset.mnist_datamodule import MNISTDataModule


@pytest.mark.parametrize("batch_size", [32, 128])
def test_mnist_datamodule(batch_size: int) -> None:
    """Tests `MNISTDataModule` to verify that it can be downloaded correctly, that the necessary
    attributes were created (e.g., the dataloader objects), and that dtypes and batch sizes
    correctly match.

    :param batch_size: Batch size of the data to be loaded by the dataloader.
    """
    data_dir = "data/"

    dm = MNISTDataModule(data_dir=data_dir, batch_size=batch_size)
    dm.prepare_data()

    assert not dm.data_train and not dm.data_val and not dm.data_test
    assert Path(data_dir, "MNIST").exists()
    assert Path(data_dir, "MNIST", "raw").exists()

    dm.setup()
    assert dm.data_train and dm.data_val and dm.data_test
    assert dm.train_dataloader() and dm.val_dataloader() and dm.test_dataloader()

    num_datapoints = len(dm.data_train) + len(dm.data_val) + len(dm.data_test)
    assert num_datapoints == 70_000

    batch = next(iter(dm.train_dataloader()))
    x, y = batch
    assert len(x) == batch_size
    assert len(y) == batch_size
    assert x.dtype == torch.float32
    assert y.dtype == torch.int64


def test_stratified_folds(tiny_mnist):
    seen = set()
    counts = []
    for fold in range(5):
        dm = MNISTDataModule(data_dir=tiny_mnist, fold=fold)
        dm.setup()
        train, val = set(dm.data_train.indices), set(dm.data_val.indices)
        assert not train & val and not seen & val
        assert train | val == set(range(32))
        assert len(val) in (6, 7)
        seen.update(val)
        counts.append(torch.bincount(dm.data_val.dataset.targets[list(val)], minlength=10))
        assert not dm.data_test.train and dm.data_train.dataset.train
        worker = MNISTDataModule(data_dir=tiny_mnist, fold=fold)
        worker.setup(rank=1, world_size=2)
        assert worker.data_val.indices == dm.data_val.indices
        worker.load_state_dict(dm.state_dict())
        with pytest.raises(ValueError, match="fold"):
            worker.load_state_dict({**dm.state_dict(), "fold": fold + 1})
    assert seen == set(range(32))
    totals = torch.stack(counts)
    assert (totals.amax(0) - totals.amin(0) <= 1).all()


@pytest.mark.parametrize("fold, k", [(-1, 5), (5, 5), (0, 1), (0, 33)])
def test_invalid_fold(tiny_mnist, fold, k):
    with pytest.raises(ValueError, match="fold"):
        MNISTDataModule(data_dir=tiny_mnist, fold=fold, num_folds=k).setup()


def test_seeded_sampler_and_split(tiny_mnist):
    from source.utils.seed import set_loader_epoch

    def make(seed, rank):
        data = MNISTDataModule(tiny_mnist, (24, 8, 32), seed=seed)
        data.setup(rank=rank, world_size=2)
        return data, data.train_dataloader()

    a, left = make(42, 0)
    b, right = make(42, 1)
    c, other = make(0, 0)
    assert a.fingerprint() == b.fingerprint() == c.fingerprint()
    assert left.generator.initial_seed() != right.generator.initial_seed()
    order = list(left.sampler)
    assert not set(order).intersection(right.sampler)
    assert order != list(other.sampler)
    set_loader_epoch(left, 1)
    assert order != list(left.sampler)


def test_official_split_is_isolated(tiny_mnist):
    from source.dataset.loader import DataLoaders

    data = MNISTDataModule(tiny_mnist, (24, 8, 32))
    data.setup()
    assert isinstance(data, DataLoaders)
    assert data.data_train.dataset.train and data.data_val.dataset.train
    assert not data.data_test.train
    assert not set(data.data_train.indices).intersection(data.data_val.indices)
    legacy = MNISTDataModule(tiny_mnist, (32, 15, 17), split="legacy")
    legacy.setup()
    assert len(legacy.data_test) == 17
