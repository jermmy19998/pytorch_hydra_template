"""Read regression labels from fold.csv."""

from .dataset import FoldDataset


class RegressionDataset(FoldDataset):
    def target(self, row):
        return float(self.label(row))
