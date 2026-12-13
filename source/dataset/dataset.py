"""Build CSV-backed image subsets or use the bundled MNIST example."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import ConcatDataset, Subset, random_split
from torchvision.datasets import MNIST

from .components.folds import stratified_indices
from .components.images import CSVImages
from .components.manifest import digest as digest_rows
from .components.manifest import training_rows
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
        fold_csv=None,
        columns=None,
        image_root=None,
        input_type="2d",
        image_size=28,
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
            fold_csv=fold_csv,
            columns=columns,
            image_root=image_root,
            input_type=input_type,
            image_size=image_size,
        )
        self.rows = training_rows(vars(self.hparams)) if fold_csv else None
        self.external = bool(self.rows and any(r.get("filepath") for r in self.rows.values()))
        self.transforms = mnist_transforms()
        self.data_train = self.data_val = self.data_test = None
        self.batch_size_per_device = batch_size
        self.rank, self.world_size = 0, 1

    def prepare_data(self):
        if self.external:
            for r in self.rows.values():
                if not r.get("filepath") or not Path(r["filepath"]).is_file():
                    raise ValueError(f"Missing input image: {r.get('filepath')}")
            return
        for train in (True, False):
            MNIST(self.hparams.data_dir, train=train, download=True)

    def setup(self, stage=None, *, rank=0, world_size=1):
        self.rank, self.world_size = rank, world_size
        self.batch_size_per_device, remainder = divmod(self.hparams.batch_size, world_size)
        if remainder or not self.batch_size_per_device:
            raise ValueError("Global batch_size must be a positive multiple of world_size")
        if self.data_train is not None:
            return
        if self.rows:
            hp = self.hparams
            if hp.fold not in {r["fold"] for r in self.rows.values()}:
                raise ValueError("Missing requested fold in CSV")
            if self.external:
                pool = CSVImages(self.rows, hp.input_type, hp.image_size, hp.task)
            else:
                pool = MNIST(hp.data_dir, train=True, transform=self.transforms)
                self.data_test = MNIST(hp.data_dir, train=False, transform=self.transforms)
                for i, r in self.rows.items():
                    if (
                        type(i) is not int
                        or not 0 <= i < len(pool)
                        or (str(r.get("target", "")) and int(r["target"]) != int(pool.targets[i]))
                    ):
                        raise ValueError(f"Unknown MNIST ID or target mismatch: {i}")
            train, val, held = [], [], []
            for i, (idx, r) in enumerate(self.rows.items()):
                index = i if self.external else idx
                if r["fold"] == hp.fold:
                    val.append(index)
                    held.append(r)
                else:
                    train.append(index)
            self.data_train, self.data_val = Subset(pool, train), Subset(pool, val)
            self.data_val.records = held
        elif self.hparams.fold is not None:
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
        if self.rows:
            digest.update(bytes.fromhex(digest_rows(self.rows)))
        if self.external:
            for path in sorted({r["filepath"] for r in self.rows.values()}):
                with open(path, "rb") as stream:
                    digest.update(hashlib.file_digest(stream, "sha256").digest())
            return digest.hexdigest()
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
        if self.rows:
            return {
                "fold": self.hparams.fold,
                "fold_sha256": digest_rows(self.rows),
                "input_type": self.hparams.input_type,
                "image_size": list(self.hparams.image_size)
                if hasattr(self.hparams.image_size, "__iter__")
                else self.hparams.image_size,
            }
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
        if self.rows and not self.external and "fold_seed" in state_dict:
            labels = self.data_val.dataset.targets
            if self.hparams.task == "regression":
                labels = torch.zeros_like(labels)
            train, val = stratified_indices(
                labels, state_dict["fold"], state_dict["num_folds"], state_dict["fold_seed"]
            )
            if (
                state_dict["fold"] == self.hparams.fold
                and self.data_train.indices == train
                and self.data_val.indices == val
            ):
                return
        if state_dict != self.state_dict():
            raise ValueError(
                "Checkpoint fold settings differ: check data.fold, data.num_folds and data.fold_seed"
            )
