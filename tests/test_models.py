"""Registry (factory) and freezing rules."""
import pytest
import torch.nn as nn

from src.model import (
    CUSTOM_CNN, MODELS, RESNET_CNN_FE, RESNET_CNN_FT, ResNetTransfer, build_model,
)

N_CLASSES = 3


@pytest.mark.parametrize("name", list(MODELS))
def test_registry_builds_every_model(name):
    assert isinstance(build_model(name, N_CLASSES, pretrained=False), nn.Module)


def test_unknown_model_name_raises_helpful_error():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("does-not-exist", N_CLASSES)


def _trainable(model):
    return [n for n, p in model.named_parameters() if p.requires_grad]


def test_feature_extraction_trains_only_the_head():
    names = _trainable(build_model(RESNET_CNN_FE, N_CLASSES, pretrained=False))
    assert names and all(n.startswith("net.fc.") for n in names)


def test_fine_tuning_trains_layer4_and_the_head():
    names = _trainable(build_model(RESNET_CNN_FT, N_CLASSES, pretrained=False))
    assert all(n.startswith(("net.layer4.", "net.fc.")) for n in names)
    assert any(n.startswith("net.layer4.") for n in names)


def test_custom_cnn_trains_everything():
    model = build_model(CUSTOM_CNN, N_CLASSES)
    assert all(p.requires_grad for p in model.parameters())


def test_head_size_follows_n_classes():
    model = ResNetTransfer(7, weights=None)
    assert model.net.fc.out_features == 7


@pytest.mark.parametrize("name", [RESNET_CNN_FE, RESNET_CNN_FT])
def test_frozen_backbone_stays_in_eval_mode_while_training(name):
    model = build_model(name, N_CLASSES, pretrained=False)
    model.train()

    assert model.training is True
    assert model.net.training is False            # backbone: BatchNorm frozen
    assert model.net.fc.training is True          # new head: learning
    assert model.net.layer4.training is (name == RESNET_CNN_FT)
