from torch import nn

from src.model import register_model

MODEL_NAME: str = "linear"

@register_model(MODEL_NAME)
class Linear(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()

    def forward(self, X):
        ...

    def __str__(self) -> str:
        return MODEL_NAME
