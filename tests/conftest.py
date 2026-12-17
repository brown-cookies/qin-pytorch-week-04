"""Shared test fixtures."""
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import TensorDataset

from src.dataset import load_caltech
from src.loader import make_loader

# Small images keep the tests fast. 96 is the smallest size MyCNN can handle
# (its 4 conv blocks shrink the image; below ~80px it would vanish).
TINY_IMAGE_SIZE = 96
TINY_N_CLASSES = 3


@pytest.fixture()
def caltech_datasets():
    """Real Caltech-101 (downloads on first use). Only test_data.py needs it."""
    data_train = load_caltech(path="./datasets", size=224, download=True, train=True)
    data_eval = load_caltech(path="./datasets", size=224, download=True, train=False)
    return data_train, data_eval


@pytest.fixture
def sample_image():
    """A 400x300 synthetic RGB image (no files needed)."""
    height, width = 300, 400
    y, x = np.mgrid[0:height, 0:width]
    image = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    return Image.fromarray(image, mode="RGB")


@pytest.fixture
def make_tiny_loaders():
    """Factory for (train_loader, val_loader) made of 12 random images.

    Same seed -> same data, so two runs can be compared exactly.
    """
    def factory(seed=0):
        torch.manual_seed(seed)
        images = torch.randn(12, 3, TINY_IMAGE_SIZE, TINY_IMAGE_SIZE)
        labels = torch.randint(0, TINY_N_CLASSES, (12,))

        train_loader = make_loader(
            TensorDataset(images[:8], labels[:8]),
            batch_size=4, num_workers=0, shuffle=True)
        val_loader = make_loader(
            TensorDataset(images[8:], labels[8:]),
            batch_size=4, num_workers=0, shuffle=False)
        return train_loader, val_loader

    return factory
