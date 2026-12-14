"""Build the task loss independently of the model and optimizer."""

from hydra.utils import call as initialize


def build_loss(config, device, task=None):
    """Return a callable taking raw model outputs and targets."""
    allowed = {
        "torch.nn.CrossEntropyLoss": ("classification", "segmentation"),
        "torch.nn.L1Loss": ("regression",),
        "torch.nn.MSELoss": ("regression",),
        "builtins.sum": ("detection",),
    }
    target = config.get("_target_")
    if task and target in allowed and task not in allowed[target]:
        raise ValueError(f"Incompatible loss for task={task}: {target}")
    loss = initialize(config)
    return loss.to(device) if hasattr(loss, "to") else loss
