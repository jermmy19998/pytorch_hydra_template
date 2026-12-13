"""MNIST input pipeline. Keep the original seeded split for experiment comparability."""

from types import SimpleNamespace

import torch
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler, random_split
from torchvision import transforms
from torchvision.datasets import MNIST


class MNISTDataModule:
    num_classes = 10

    def __init__(
        self,
        data_dir="data/",
        train_val_test_split=(55000, 5000, 10000),
        batch_size=64,
        num_workers=0,
        pin_memory=False,
    ):
        self.hparams = SimpleNamespace(
            data_dir=data_dir,
            train_val_test_split=tuple(train_val_test_split),
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        self.transforms = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )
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
        if self.data_train is None:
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
        return DataLoader(
            dataset,
            batch_size=self.batch_size_per_device,
            shuffle=train and sampler is None,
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
        return {}

    def load_state_dict(self, state_dict):
        pass
