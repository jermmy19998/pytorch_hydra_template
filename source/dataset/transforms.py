"""Instantiate the configured Albumentations pipelines for 2D images."""

import os

from configs import instantiate

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")


def train_transform(config):
    return instantiate(config.train, _convert_="all")


def valid_transform(config):
    return instantiate(config.valid, _convert_="all")
