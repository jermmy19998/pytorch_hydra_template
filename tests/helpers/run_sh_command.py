"""Run CLI smoke tests with the current interpreter on all supported platforms."""

import subprocess
import sys


def run_sh_command(command: list[str]) -> None:
    subprocess.run([sys.executable, *command], check=True)
