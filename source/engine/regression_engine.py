"""Scalar regression with one prediction per sample."""


def model_output(model, images):
    outputs = model(images)
    if outputs.ndim == 1 or (outputs.ndim == 2 and outputs.shape[1] == 1):
        return outputs.float().reshape(-1)
    raise ValueError("Regression requires a scalar output per sample")


def forward_batch(model, images, targets, criterion):
    if targets.numel() != len(images):
        raise ValueError("Expected one regression target per sample")
    targets = targets.float().reshape(-1)
    outputs = model_output(model, images)
    return criterion(outputs, targets), outputs, targets


def predictions_from_logits(outputs):
    return outputs
