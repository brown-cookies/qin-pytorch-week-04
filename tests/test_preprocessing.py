"""The pretrained-contract tests: our preprocessing must match torchvision's."""
import pytest
import torch
from torchvision.models import ResNet50_Weights
from torchvision.transforms import v2

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, eval_tf, train_tf

IMAGE_SIZE = 224
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


def test_eval_transform_is_deterministic(sample_image):
    img1 = eval_tf(IMAGE_SIZE)(sample_image)
    img2 = eval_tf(IMAGE_SIZE)(sample_image)
    assert torch.allclose(img1, img2)


def test_eval_transform_should_match_published_resnet50_weights(sample_image):
    # The official preset for these weights is the source of truth.
    expected = WEIGHTS.transforms()(sample_image)
    actual = eval_tf(IMAGE_SIZE)(sample_image)
    assert torch.allclose(actual, expected, rtol=0, atol=1e-5)


def test_eval_transform_should_return_expected_image_shape(sample_image):
    image = eval_tf(IMAGE_SIZE)(sample_image)
    assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert image.dtype == torch.float32
    assert torch.isfinite(image).all()


def test_imagenet_normalization_should_match_published_weights():
    preset = WEIGHTS.transforms()
    assert IMAGENET_MEAN == pytest.approx(preset.mean)
    assert IMAGENET_STD == pytest.approx(preset.std)


def test_training_transform_should_apply_random_augmentation():
    ops = train_tf(IMAGE_SIZE).transforms
    assert any(isinstance(op, v2.RandomResizedCrop) for op in ops)
    assert any(isinstance(op, v2.RandomHorizontalFlip) for op in ops)


def test_grayscale_image_is_converted_to_three_channels():
    from PIL import Image
    gray = Image.new("L", (300, 200), color=128)
    assert eval_tf(IMAGE_SIZE)(gray).shape == (3, IMAGE_SIZE, IMAGE_SIZE)
