"""Classification task; Hydra injects the network and optimizer factories."""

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
        if self.compile_net and stage == "train":
            self.net.compile()

    def configure_optimizers(self):
        optimizer = self.optimizer_factory(params=self.parameters())
        scheduler = self.scheduler_factory(optimizer=optimizer) if self.scheduler_factory else None
        return optimizer, scheduler
