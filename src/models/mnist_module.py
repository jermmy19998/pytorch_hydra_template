"""Classification task, independent of the training loop."""

from torch import nn


class MNISTModule(nn.Module):
    def __init__(self, net, optimizer, scheduler=None, compile=False):
        super().__init__()
        self.net = net
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.compile_net = compile
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.net(x)

    def setup(self, stage):
        if self.compile_net and stage == "fit":
            self.net.compile()

    def model_step(self, batch, forward=None):
        x, y = batch
        logits = (forward if forward is not None else self)(x)
        return self.criterion(logits, y), logits.argmax(dim=1), y

    def training_step(self, batch, batch_idx, *, forward=None):
        # Route the actual forward through DDP so gradient hooks run.
        return self.model_step(batch, forward)

    def validation_step(self, batch, batch_idx):
        return self.model_step(batch)

    def test_step(self, batch, batch_idx):
        return self.model_step(batch)

    def configure_optimizers(self):
        optimizer = self.optimizer_factory(params=self.parameters())
        scheduler = self.scheduler_factory(optimizer=optimizer) if self.scheduler_factory else None
        return optimizer, scheduler


# Keep old Hydra target strings importable.
MNISTLitModule = MNISTModule
