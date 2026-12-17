"""Frozen parts must not change during training (weights AND BatchNorm stats)."""
import pytest
import torch

from src.config import Config
from src.model import RESNET_CNN_FE, RESNET_CNN_FT, build_model
from src.train import _train_one_epoch, build_optimizer

N_CLASSES = 3
MODELS_UNDER_TEST = [RESNET_CNN_FE, RESNET_CNN_FT]


def _train_one_epoch_on_tiny_data(name, make_tiny_loaders):
    train_loader, _ = make_tiny_loaders()
    model = build_model(name, N_CLASSES, pretrained=False)
    optimizer = build_optimizer(model, Config(lr=1e-3))

    snapshot_before = {
        "params": {n: p.detach().clone() for n, p in model.named_parameters()
                   if not p.requires_grad},
        "buffers": {n: b.detach().clone() for n, b in model.net.named_buffers()
                    # In fine-tuning, layer4 is allowed to update its BN stats.
                    if not (name == RESNET_CNN_FT and n.startswith("layer4."))},
    }

    _train_one_epoch(model=model, train_loader=train_loader, optimizer=optimizer,
                     criterion=torch.nn.CrossEntropyLoss(), device="cpu")
    return model, snapshot_before


@pytest.mark.parametrize("name", MODELS_UNDER_TEST)
def test_frozen_params_are_unchanged_after_train(name, make_tiny_loaders):
    model, before = _train_one_epoch_on_tiny_data(name, make_tiny_loaders)
    after = dict(model.named_parameters())

    for n, value in before["params"].items():
        assert torch.equal(value, after[n].detach()), f"frozen param changed: {n}"


@pytest.mark.parametrize("name", MODELS_UNDER_TEST)
def test_frozen_buffers_are_unchanged_after_train(name, make_tiny_loaders):
    model, before = _train_one_epoch_on_tiny_data(name, make_tiny_loaders)
    after = dict(model.net.named_buffers())

    for n, value in before["buffers"].items():
        assert torch.equal(value, after[n]), f"frozen buffer changed: {n}"
