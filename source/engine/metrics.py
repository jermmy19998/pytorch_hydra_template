"""Instantiate the configured TorchMetrics component."""

from configs import default_preset, instantiate


def metric(config=None, *, distributed=False):
    if config is None:
        config = default_preset("metric")
    return instantiate(config.get("acc"), sync_on_compute=distributed)
