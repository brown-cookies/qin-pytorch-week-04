import torch
from torch import nn

from src.data.preprocessor import Preprocessor
from src.data.vocabulary import PAD_ID
from src.model import register_model

MODEL_NAME: str = "linear"

@register_model(MODEL_NAME)
class Linear(nn.Module):
    def __init__(self, n_classes: int, preprocessor: Preprocessor):
        super().__init__()
        if preprocessor.vocabulary is None:
            raise ValueError("Build the vocabulary before creating the model")

        self.vocabulary_size: int = len(preprocessor.vocabulary)
        self.n_classes: int = n_classes
        self.net = nn.Linear(self.vocabulary_size, self.n_classes)

    def forward(self, X):
        mask = torch.ne(X, PAD_ID)
        counts = torch.zeros(X.size(0), self.vocabulary_size, device=X.device)
        counts.scatter_add_(1, X, mask.to(counts.dtype))

        return self.net(counts)

    def __str__(self) -> str:
        return MODEL_NAME
