from torch import nn

from src.model import register_model

MODEL_NAME: str = "transformer"

@register_model(MODEL_NAME)
class Transformer(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()

    def forward(self, X):
        ...

    def __str__(self) -> str:
        return MODEL_NAME
