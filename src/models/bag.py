import torch
from torch import nn

from src.data.preprocessor import Preprocessor
from src.data.vocabulary import PAD_ID
from src.model import register_model

MODEL_NAME: str = "bag"

@register_model(MODEL_NAME)
class Bag(nn.Module):
    def __init__(self, n_classes: int, preprocessor: Preprocessor):
        super().__init__()
        if preprocessor.vocabulary is None:
            raise ValueError("Build the vocabulary before creating the model")

        self.vocabulary_size: int = len(preprocessor.vocabulary)
        self.n_classes: int = n_classes
        self.embedding = nn.Embedding(self.vocabulary_size, 128, PAD_ID)
        self.net = nn.Linear(128, self.n_classes)

    def forward(self, X):
        mask = torch.ne(X, PAD_ID).unsqueeze(-1)
        embedding = self.embedding(X)
        numerator = (embedding * mask).sum(dim=1)
        denominator = mask.sum(dim=1).clamp(min=1)
        average = numerator / denominator

        return self.net(average)

    def __str__(self) -> str:
        return MODEL_NAME
