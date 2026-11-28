"""Disk-backed Flowers input for the CPU loader and end-to-end benchmarks."""
from pathlib import Path

import torch
from torch.utils.data import Dataset


class FlowerPhotos(Dataset):
    classes = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
    num_classes = len(classes)

    def __init__(self, root: Path, size: int, image_size: int, seed: int, cycle_images: int | None = None):
        self.root = root.resolve()
        self.size = size
        self.cycle_images = size if cycle_images is None else cycle_images
        self.image_size = image_size
        samples = []
        for label, name in enumerate(self.classes):
            paths = sorted((self.root / name).glob("*.jpg"))
            if not paths:
                raise ValueError(f"No Flowers JPEGs in {self.root / name}; check --flowers-root")
            samples.extend((path, label) for path in paths)
        order = torch.randperm(len(samples), generator=torch.Generator().manual_seed(seed))
        self.samples = [samples[i] for i in order.tolist()]

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        import numpy as np
        from PIL import Image

        path, label = self.samples[index % self.cycle_images % len(self.samples)]
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            pixels = np.array(rgb)
        return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255), label
