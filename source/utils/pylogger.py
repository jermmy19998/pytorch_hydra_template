import logging
from functools import wraps

import torch.distributed as dist


def current_rank():
    return dist.get_rank() if dist.is_initialized() else 0


def rank_zero_only(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not current_rank():
            return fn(*args, **kwargs)

    return wrapped


class RankedLogger(logging.LoggerAdapter):
    def __init__(self, name=__name__, rank_zero_only=False, extra=None):
        super().__init__(logging.getLogger(name), extra or {})
        self.rank_zero_only = rank_zero_only

    def log(self, level, msg, *args, rank=None, **kwargs):
        actual = current_rank()
        if (self.rank_zero_only and actual) or rank not in (None, actual):
            return
        super().log(level, f"[rank {actual}] {msg}", *args, **kwargs)
