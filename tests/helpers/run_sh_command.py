"""Run CLI smoke tests with the current interpreter on all supported platforms."""

import os
import subprocess
import sys


def run_sh_command(command: list[str]) -> None:
    subprocess.run([sys.executable, *command], check=True)


def run_ddp(command: list[str], *, timeout: int = 600) -> None:
    """Run two local ranks without relying on the runner's DNS hostname."""
    env = os.environ.copy()
    args = ["--standalone"]
    if sys.platform == "win32":
        # Windows wheels may lack libuv even in the torchrun agent itself.
        args = ["--rdzv-backend=c10d", "--rdzv-conf=store_type=file"]
        env.update(USE_LIBUV="0", TORCH_DISABLE_SHARE_RDZV_TCP_STORE="1")
    elif sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            *args,
            "--local-addr=127.0.0.1",
            "--nproc-per-node=2",
            *command,
        ],
        check=True,
        timeout=timeout,
        env=env,
    )
