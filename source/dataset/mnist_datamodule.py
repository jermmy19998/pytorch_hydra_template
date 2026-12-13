"""MNIST input pipeline. Keep the original seeded split for experiment comparability."""

from types import SimpleNamespace

import torch
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler, Subset, random_split
from torchvision.datasets import MNIST

from .components.folds import stratified_indices
from .components.transforms import mnist_transforms


class MNISTDataModule:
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
                pool.targets, self.hparams.fold, self.hparams.num_folds, self.hparams.fold_seed
            )
            self.data_train, self.data_val = Subset(pool, train), Subset(pool, val)
            self.data_test = MNIST(self.hparams.data_dir, train=False, transform=self.transforms)
        else:
            dataset = ConcatDataset(
                [
                    MNIST(self.hparams.data_dir, train=t, transform=self.transforms)
                    for t in (True, False)
                ]
            )
            self.data_train, self.data_val, self.data_test = random_split(
                dataset,
                self.hparams.train_val_test_split,
                generator=torch.Generator().manual_seed(42),
            )

    def _loader(self, dataset, train=False):
        sampler = None
        if self.world_size > 1:
            # Training requires equal step counts. Evaluation must not count padded examples.
            sampler = (
                DistributedSampler(dataset, self.world_size, self.rank)
                if train
                else range(self.rank, len(dataset), self.world_size)
            )
        # BatchNorm1d cannot train on a singleton tail. Never drop validation samples.
        local_count = len(sampler) if sampler is not None else len(dataset)
        drop_tail = train and local_count > 1 and local_count % self.batch_size_per_device == 1
        return DataLoader(
            dataset,
            batch_size=self.batch_size_per_device,
            shuffle=train and sampler is None,
            drop_last=drop_tail,
            sampler=sampler,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
        )

    def train_dataloader(self):
        return self._loader(self.data_train, True)

    def val_dataloader(self):
        return self._loader(self.data_val)

    def test_dataloader(self):
        return self._loader(self.data_test)

    def teardown(self, stage=None):
        pass

    def state_dict(self):
        if self.hparams.fold is None:
            return {}
        return {key: getattr(self.hparams, key) for key in ("fold", "num_folds", "fold_seed")}

    def load_state_dict(self, state_dict):
        if state_dict != self.state_dict():
            raise ValueError(
                "Checkpoint fold settings differ: check data.fold, data.num_folds and data.fold_seed"
            )
