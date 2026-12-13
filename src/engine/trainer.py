"""Explicit PyTorch fit, validation, test and epoch-boundary resume."""

import logging
import random
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .callbacks import EarlyStopping, ModelCheckpoint, RichModelSummary, RichProgressBar
from .distributed import device_for

log = logging.getLogger(__name__)


def batch_count(loader, limit):
    if isinstance(limit, int) and limit > 0:
        return min(len(loader), limit)
    if isinstance(limit, float) and 0 < limit <= 1:
        return max(1, int(len(loader) * limit))
    raise ValueError("Expected a positive batch count or fraction in (0,1]")


class Trainer:
    def __init__(
        self,
        default_root_dir=".",
        min_epochs=1,
        max_epochs=10,
        accelerator="cpu",
        devices=1,
        check_val_every_n_epoch=1,
        deterministic=False,
        precision=32,
        gradient_clip_val=None,
        limit_train_batches=1.0,
        limit_val_batches=1.0,
        limit_test_batches=1.0,
        fast_dev_run=False,
        overfit_batches=0,
        val_check_interval=1.0,
        detect_anomaly=False,
        profiler=None,
        strategy="auto",
        sync_batchnorm=False,
        num_nodes=1,
        callbacks=(),
        logger=(),
    ):
        if strategy not in ("auto", "ddp", "ddp_spawn") or num_nodes != 1:
            raise ValueError("Only single-node execution is supported")
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        if devices != self.world_size:
            raise ValueError("Use the training/evaluation entry point to launch multiple devices")
        self.device = device_for(accelerator, self.rank)
        self.default_root_dir = default_root_dir
        self.min_epochs = min_epochs
        self.max_epochs = 1 if fast_dev_run else max_epochs
        self.check_every = check_val_every_n_epoch
        self.interval = val_check_interval
        self.deterministic = deterministic
        self.detect_anomaly = detect_anomaly
        if profiler not in (None, "simple"):
            raise ValueError("Supported profiler: simple")
        self.profiler = profiler
        self.clip = gradient_clip_val
        self.sync_bn = sync_batchnorm
        self.overfit = overfit_batches
        self.limits = {
            "train": limit_train_batches,
            "val": limit_val_batches,
            "test": limit_test_batches,
        }
        if fast_dev_run or overfit_batches:
            self.limits = dict.fromkeys(self.limits, int(fast_dev_run) or overfit_batches)
        self.amp_dtype = {
            "32": None,
            "32-true": None,
            "16": torch.float16,
            "16-mixed": torch.float16,
            "bf16-mixed": torch.bfloat16,
            "bf16": torch.bfloat16,
        }[str(precision)]
        if self.device.type == "cpu" and self.amp_dtype == torch.float16:
            self.amp_dtype = torch.bfloat16
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=self.amp_dtype == torch.float16
        )
        self.callbacks = list(callbacks)
        self.loggers = list(logger) if not fast_dev_run else []
        self.logger = next(iter(self.loggers), None)

        def find(cls):
            return next((cb for cb in self.callbacks if isinstance(cb, cls)), None)

        self.checkpoint_callback = None if fast_dev_run else find(ModelCheckpoint)
        self.early = None if fast_dev_run else find(EarlyStopping)
        self.progress = find(RichProgressBar) if not self.rank else None
        self.summary = find(RichModelSummary) if not self.rank else None
        self.callback_metrics = {}
        self.current_epoch = self.global_step = 0
        self.best_acc = 0.0

    def _setup(self, model, datamodule, stage):
        self.model, self.data = model, datamodule
        if self.rank == 0:
            datamodule.prepare_data()
        if self.world_size > 1:
            dist.barrier()
        datamodule.setup(stage, rank=self.rank, world_size=self.world_size)
        model.to(self.device)
        model.setup(stage)

    def state_dict(self, weights_only=False):
        state = {
            "state_dict": self.model.state_dict(),
            "epoch": self.current_epoch,
            "global_step": self.global_step,
        }
        if weights_only:
            return state
        cb = self.checkpoint_callback
        rng = np.random.get_state()
        state.update(
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict() if self.scheduler else None,
            scaler=self.scaler.state_dict(),
            best_acc=self.best_acc,
            data=self.data.state_dict(),
            checkpoint=(cb.scores, cb.best_model_path) if cb else None,
            early=(self.early.best, self.early.wait) if self.early else None,
            rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            numpy_rng=(rng[0], rng[1].tolist(), *rng[2:]),
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )
        return state

    def _load(self, path, resume=False):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state.get("state_dict", state))
        if not resume:
            return
        if "optimizer" not in state:
            raise ValueError("Resume requires a full native checkpoint, not weights alone")
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler and state["scheduler"] is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.data.load_state_dict(state["data"])
        self.global_step = state["global_step"]
        self.best_acc = state["best_acc"]
        if self.early and state["early"]:
            self.early.best, self.early.wait = state["early"]
        cb = self.checkpoint_callback
        if cb and state["checkpoint"]:
            scores, best = state["checkpoint"]
            cb.scores = {p: v for p, v in scores.items() if Path(p).is_file()}
            cb.best_model_path = best if best in cb.scores else ""
        torch.set_rng_state(state["rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        if self.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        return state["epoch"] + 1

    def _record(self, stage, totals):
        if self.world_size > 1:
            dist.all_reduce(totals)
        loss, correct, count = totals.cpu().tolist()
        if not count:
            raise ValueError(f"No {stage} samples")
        metrics = {f"{stage}/loss": loss / count, f"{stage}/acc": correct / count}
        if stage == "val":
            self.best_acc = max(self.best_acc, correct / count)
            metrics["val/acc_best"] = self.best_acc
        self.callback_metrics.update({k: torch.tensor(v) for k, v in metrics.items()})
        if self.rank == 0:
            log.info("epoch=%d step=%d %s", self.current_epoch, self.global_step, metrics)
            for logger in self.loggers:
                logger.log_metrics({"epoch": self.current_epoch, **metrics}, self.global_step)

    def _batches(self, loader, stage, n):
        batches = islice(loader, n)
        if self.progress:
            batches = self.progress.wrap(batches, n, f"{stage} {self.current_epoch}")
        for batch in batches:
            yield tuple(t.to(self.device, non_blocking=True) for t in batch)

    @torch.inference_mode()
    def _evaluate(self, loader, stage):
        self.model.eval()
        started = perf_counter()
        if self.world_size > 1:
            for buffer in self.model.buffers():
                dist.broadcast(buffer, 0)
        totals = torch.zeros(3, device=self.device)
        step = self.model.validation_step if stage == "val" else self.model.test_step
        n = batch_count(loader, self.limits[stage])
        for i, batch in enumerate(self._batches(loader, stage, n)):
            with torch.autocast(
                self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
            ):
                loss, preds, y = step(batch, i)
            self._accumulate(totals, loss, preds, y)
        self._record(stage, totals)
        if self.profiler and not self.rank:
            log.info("%s took %.3f s", stage, perf_counter() - started)

    @staticmethod
    def _accumulate(totals, loss, preds, y):
        totals[0] += loss.detach().float() * y.numel()
        totals[1] += (preds == y).sum()
        totals[2] += y.numel()

    def _train_epoch(self, train, val):
        self.network.train()
        totals = torch.zeros(3, device=self.device)
        n = batch_count(train, self.limits["train"])
        interval = (
            self.interval if isinstance(self.interval, int) else max(1, int(n * self.interval))
        )
        validate = (self.current_epoch + 1) % self.check_every == 0
        stop = False
        for i, batch in enumerate(self._batches(train, "train", n)):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
            ):
                loss, preds, y = self.model.training_step(batch, i, forward=self.network)
            self.scaler.scale(loss).backward()
            if self.clip:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.global_step += 1
            self._accumulate(totals, loss, preds, y)
            if validate and ((i + 1) % interval == 0 or i + 1 == n):
                self._evaluate(val, "val")
                self.network.train()
                if self.early and not self.early.check_on_train_epoch_end:
                    stop = self.early.check(self.callback_metrics)
                    if stop and self.current_epoch + 1 >= self.min_epochs:
                        break
        self._record("train", totals)
        if validate and self.early and self.early.check_on_train_epoch_end:
            stop = self.early.check(self.callback_metrics)
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if validate:
                self.scheduler.step(self.callback_metrics["val/loss"])
        elif self.scheduler:
            self.scheduler.step()
        if (
            self.checkpoint_callback
            and not self.rank
            and (validate or not self.checkpoint_callback.monitor)
        ):
            self.checkpoint_callback.save(self)
        return stop and self.current_epoch + 1 >= self.min_epochs

    def fit(self, model, datamodule, ckpt_path=None):
        self._setup(model, datamodule, "fit")
        if self.sync_bn:
            self.model = model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        self.network = model
        if self.world_size > 1:
            self.network = DistributedDataParallel(
                model, device_ids=[self.rank] if self.device.type == "cuda" else None
            )
        self.optimizer, self.scheduler = model.configure_optimizers()
        start = self._load(ckpt_path, True) if ckpt_path else 0
        if self.summary:
            self.summary.show(model)
        train, val = datamodule.train_dataloader(), datamodule.val_dataloader()
        if self.overfit:
            train = torch.utils.data.DataLoader(
                datamodule.data_train,
                batch_size=datamodule.batch_size_per_device,
                sampler=range(self.rank, len(datamodule.data_train), self.world_size),
            )
            val = train
        previous = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(self.deterministic)
            with torch.autograd.set_detect_anomaly(self.detect_anomaly):
                for epoch in range(start, self.max_epochs):
                    self.current_epoch = epoch
                    if hasattr(train.sampler, "set_epoch"):
                        train.sampler.set_epoch(epoch)
                    started = perf_counter()
                    stop = self._train_epoch(train, val)
                    if self.profiler and not self.rank:
                        log.info(
                            "Epoch %d (including validation) %.3f s",
                            epoch,
                            perf_counter() - started,
                        )
                    if stop:
                        break
        finally:
            torch.use_deterministic_algorithms(previous)
            datamodule.teardown("fit")

    def test(self, model, datamodule, ckpt_path=None):
        self._setup(model, datamodule, "test")
        try:
            if ckpt_path:
                self._load(ckpt_path)
            self._evaluate(datamodule.test_dataloader(), "test")
            return [
                {k: float(v) for k, v in self.callback_metrics.items() if k.startswith("test/")}
            ]
        finally:
            datamodule.teardown("test")
