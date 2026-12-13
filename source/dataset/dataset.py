"""MNIST datasets and split metadata. Keep the official test set independent."""

import hashlib
from types import SimpleNamespace

import torch
from torch.utils.data import ConcatDataset, Subset, random_split
from torchvision.datasets import MNIST

from .components.folds import stratified_indices
from .components.transforms import mnist_transforms
from .loader import DataLoaders


class MNISTDataModule(DataLoaders):
    num_classes = 10

    def __init__(
        self,
        data_dir="data/",
        train_val_test_split=(55000, 5000, 10000),
        batch_size=64,
        num_workers=0,
        pin_memory=False,
        fold=None,
        num_folds=5,
        fold_seed=42,
        split_seed=42,
        seed=None,
        split="official",
        task="classification",
    ):
        self.hparams = SimpleNamespace(
            data_dir=data_dir,
            train_val_test_split=tuple(train_val_test_split),
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            fold=fold,
            num_folds=num_folds,
            fold_seed=fold_seed,
            split_seed=split_seed,
            seed=seed,
            split=split,
            task=task,
        )
        self.transforms = mnist_transforms()
        self.data_train = self.data_val = self.data_test = None
        self.batch_size_per_device = batch_size
        self.rank, self.world_size = 0, 1

    def prepare_data(self):
        for train in (True, False):
            MNIST(self.hparams.data_dir, train=train, download=True)

    def setup(self, stage=None, *, rank=0, world_size=1):
        self.rank, self.world_size = rank, world_size
        self.batch_size_per_device, remainder = divmod(self.hparams.batch_size, world_size)
        if remainder or not self.batch_size_per_device:
            raise ValueError("Global batch_size must be a positive multiple of world_size")
        if self.data_train is not None:
            return
        if self.hparams.fold is not None:
            pool = MNIST(self.hparams.data_dir, train=True, transform=self.transforms)
            train, val = stratified_indices(
                pool.targets
                if self.hparams.task == "classification"
                else torch.zeros(len(pool), dtype=torch.long),
                self.hparams.fold,
                self.hparams.num_folds,
                self.hparams.fold_seed,
            )
            self.data_train, self.data_val = Subset(pool, train), Subset(pool, val)
            self.data_test = MNIST(self.hparams.data_dir, train=False, transform=self.transforms)
        elif self.hparams.split == "official":
            pool = MNIST(self.hparams.data_dir, train=True, transform=self.transforms)
            self.data_test = MNIST(self.hparams.data_dir, train=False, transform=self.transforms)
            train, val, test = self.hparams.train_val_test_split
            if train + val != len(pool) or test != len(self.data_test):
                raise ValueError(
                    "Official split requires train + val = training size and test = official test size. Use data.split=legacy for pooled splits."
                )
            self.data_train, self.data_val = random_split(
                pool,
                [train, val],
                generator=torch.Generator().manual_seed(self.hparams.split_seed),
            )
        elif self.hparams.split == "legacy":
            dataset = ConcatDataset(
                [
                    MNIST(self.hparams.data_dir, train=t, transform=self.transforms)
                    for t in (True, False)
                ]
            )
            self.data_train, self.data_val, self.data_test = random_split(
                dataset,
                self.hparams.train_val_test_split,
                generator=torch.Generator().manual_seed(self.hparams.split_seed),
            )

        else:
            raise ValueError("data.split must be official or legacy")

    def fingerprint(self):
        """Hash the actual MNIST images, labels and subset membership in order."""
        digest = hashlib.sha256()
        pool = self.data_train.dataset
        datasets = pool.datasets if isinstance(pool, ConcatDataset) else [pool, self.data_test]
        for dataset in datasets:
            for tensor in (dataset.data, dataset.targets):
                digest.update(tensor.contiguous().numpy())
        for subset in (self.data_train, self.data_val, self.data_test):
            if isinstance(subset, Subset):
                digest.update(len(subset).to_bytes(8, "little"))
                digest.update(torch.as_tensor(subset.indices, dtype=torch.int64).numpy())
        return digest.hexdigest()

    def teardown(self, stage=None):
        pass

    def state_dict(self):
        if self.hparams.fold is None:
            return {
                "split": self.hparams.split,
                "split_seed": self.hparams.split_seed,
                "sizes": self.hparams.train_val_test_split,
            }
        return {key: getattr(self.hparams, key) for key in ("fold", "num_folds", "fold_seed")}

    def load_state_dict(self, state_dict):
        if state_dict == {} and self.hparams.split == "legacy" and self.hparams.fold is None:
            return
        if state_dict != self.state_dict():
            raise ValueError(
                "Checkpoint fold settings differ: check data.fold, data.num_folds and data.fold_seed"
            )
