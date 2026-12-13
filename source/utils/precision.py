from contextlib import contextmanager

import torch


def amp_dtype_for(device, precision):
    dtype = {
        "32": None,
        "32-true": None,
        "16": torch.float16,
        "16-mixed": torch.float16,
        "bf16": torch.bfloat16,
        "bf16-mixed": torch.bfloat16,
    }[str(precision)]
    return torch.bfloat16 if device.type == "cpu" and dtype == torch.float16 else dtype


@contextmanager
def training_flags(deterministic, detect_anomaly, benchmark=False):
    cudnn = torch.backends.cudnn
    old_flags = cudnn.deterministic, cudnn.benchmark
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        cudnn.deterministic = deterministic
        cudnn.benchmark = benchmark and not deterministic
        torch.use_deterministic_algorithms(deterministic)
        with torch.autograd.set_detect_anomaly(detect_anomaly):
            yield
    finally:
        cudnn.deterministic, cudnn.benchmark = old_flags
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
