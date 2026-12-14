"""Read classification labels from fold.csv."""

from .dataset import FoldDataset


class ClassificationDataset(FoldDataset):
    def target(self, row):
        return int(self.label(row))
