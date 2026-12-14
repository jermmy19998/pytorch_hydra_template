"""Classification logits, loss and class probabilities."""


def model_output(model, images):
    return model(images)


def forward_batch(model, images, targets, criterion):
    logits = model_output(model, images)
    return criterion(logits, targets), logits, targets


def predictions_from_logits(logits):
    return logits.float().softmax(dim=1)
