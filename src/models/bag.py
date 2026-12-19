import torch.nn as nn

from src.model import register_model


@register_model("bag")
class bag(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()

    def forward(self, X):
        ...
