"""Reusable loader construction, worker seeds and distributed sampling."""

import torch
from torch.utils.data import DataLoader, DistributedSampler

from source.utils.seed import seed_worker


class DataLoaders:
    def _loader(self, dataset, train=False):
        seed = self.hparams.seed
        sampler = None
        if self.world_size > 1:
            # Training requires equal step counts. Evaluation must not count padded examples.
            sampler = (
                DistributedSampler(dataset, self.world_size, self.rank, seed=seed or 0)
                if train
                else range(self.rank, len(dataset), self.world_size)
            )
        # BatchNorm1d cannot train on a singleton tail. Never drop validation samples.
        local_count = len(sampler) if sampler is not None else len(dataset)
        drop_tail = train and local_count > 1 and local_count % self.batch_size_per_device == 1
        # Keep sampler order shared across ranks but worker streams independent.
        stream = 0 if train else 1 if dataset is self.data_val else 2
        base = ((seed or 0) + (self.rank * 3 + stream) * 1_000_003) % 2**64
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size_per_device,
            shuffle=train and sampler is None,
            drop_last=drop_tail,
            sampler=sampler,
            generator=torch.Generator().manual_seed(base) if seed is not None else None,
            worker_init_fn=seed_worker if seed is not None else None,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
        )

        if seed is not None:
            loader.epoch_seed = base
        return loader

    def train_dataloader(self):
        return self._loader(self.data_train, True)

    def val_dataloader(self):
        return self._loader(self.data_val)

    def test_dataloader(self):
        return self._loader(self.data_test)

    def oof_dataloader(self):
        return DataLoader(
            self.data_val,
            batch_size=self.batch_size_per_device,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
        )
