"""Torchvision detectors return training losses or evaluation predictions."""


def model_output(model, images):
    return model(images)


def forward_batch(model, images, targets, criterion):
    if model.training:
        losses = model(images, targets)
        return (criterion or sum)(losses.values()), None, targets
    return None, model_output(model, images), targets


def predictions_from_logits(outputs):
    return outputs
