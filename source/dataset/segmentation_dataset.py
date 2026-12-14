"""Read aligned images and semantic class-ID masks."""

from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

from .dataset import FoldDataset


def mask(row, size, classes):
    with Image.open(row["mask_path"]) as source:
        y = F.pil_to_tensor(source)
    if y.shape != (1, *size):
        raise ValueError("Expected a single-channel class-ID mask aligned to the RGB image")
    y = y[0].long()
    if y.min() < 0 or y.max() >= classes:
        raise ValueError("Mask class IDs must be in [0, num_classes)")
    return tv_tensors.Mask(y)


class SegmentationDataset(FoldDataset):
    drop_singleton = False

    def prepare(self, row, image, index):
        size = [self.size, self.size]
        x = self.normalize(F.resize(image, size))
        if self.predict:
            return x
        return x, F.resize(mask(row, image.shape[-2:], self.classes), size)
