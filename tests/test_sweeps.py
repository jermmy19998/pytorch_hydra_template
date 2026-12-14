from pathlib import Path

import pytest

from tests.helpers.run_if import RunIf
from tests.helpers.run_sh_command import run_ddp, run_sh_command


@pytest.fixture
def sweep(tmp_path: Path, tiny_mnist):
    return [
        "source/train.py",
        "-m",
        f"paths.data_dir={tiny_mnist.as_posix()}",
        "fold=0",
        f"hydra.sweep.dir={tmp_path.as_posix()}",
    ]


@pytest.mark.slow
def test_experiments(sweep) -> None:
    command = [
        *sweep,
        "experiment=glob(*)",
        "trainer.fast_dev_run=true",
        "logger=[]",
    ]
    run_sh_command(command)


@pytest.mark.slow
def test_hydra_sweep(sweep) -> None:
    command = [
        *sweep,
        "optimizer.lr=0.005,0.01",
        "trainer.fast_dev_run=true",
        "logger=[]",
    ]

    run_sh_command(command)


@pytest.mark.slow
def test_hydra_sweep_ddp_sim(sweep) -> None:
    command = [
        *sweep,
        "trainer=ddp_sim",
        "trainer.max_epochs=3",
        "trainer.limit_train_batches=0.01",
        "trainer.limit_val_batches=0.1",
        "optimizer.lr=0.005,0.01,0.02",
        "logger=[]",
    ]
    run_ddp(command)


@pytest.mark.slow
def test_optuna_sweep(sweep) -> None:
    command = [
        *sweep,
        "hparams_search=mnist_optuna",
        "hydra.sweeper.n_trials=10",
        "hydra.sweeper.sampler.n_startup_trials=5",
        "trainer.fast_dev_run=true",
        "logger=[]",
    ]
    run_sh_command(command)


@RunIf(wandb=True)
@pytest.mark.slow
def test_optuna_sweep_ddp_sim_wandb(sweep) -> None:
    command = [
        *sweep,
        "hparams_search=mnist_optuna",
        "hydra.sweeper.n_trials=5",
        "trainer=ddp_sim",
        "trainer.max_epochs=3",
        "trainer.limit_train_batches=0.01",
        "trainer.limit_val_batches=0.1",
        "logger=wandb",
    ]
    run_ddp(command)
