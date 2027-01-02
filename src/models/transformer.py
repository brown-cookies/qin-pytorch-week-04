import math

import torch
from torch import nn

from src.data.preprocessor import Preprocessor
from src.data.vocabulary import PAD_ID
from src.model import register_model

MODEL_NAME: str = "transformer"

def scaled_dot_product_attention(mask, q, k, v):
    mask = mask.unsqueeze(-2)
    score = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    score = score.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(score, dim=2)
    weights = weights.masked_fill(~mask, 0)
    out = (weights @ v)

    return out

@register_model(MODEL_NAME)
class Transformer(nn.Module):
    def __init__(self, n_classes: int, preprocessor: Preprocessor):
        super().__init__()
        if preprocessor.vocabulary is None:
            raise ValueError("Build the vocabulary before creating the model")

        self.vocabulary_size: int = len(preprocessor.vocabulary)
        self.n_classes: int = n_classes
        self.embedding = nn.Embedding(self.vocabulary_size, 128, PAD_ID)
        self.pos_embedding = nn.Embedding(preprocessor.max_length, 128)
        self.dropout = nn.Dropout(0.1)
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(128)
        self.query = nn.Linear(128, 128)
        self.key = nn.Linear(128, 128)
        self.value = nn.Linear(128, 128)
        self.ffn = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )
        self.net = nn.Linear(128, self.n_classes)

    def forward(self, X):
        _, text_length  = X.shape
        mask = torch.ne(X, PAD_ID)
        pos = torch.arange(text_length, device=X.device)
        embed = self.embedding(X)
        pos_embed = self.pos_embedding(pos)
        x = self.dropout(embed + pos_embed)
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        out = scaled_dot_product_attention(mask, query, key, value)
        norm1 = self.norm1(x + out)
        ffn = self.ffn(norm1)
        norm2 = self.norm2(norm1 + ffn)
        numerator = (norm2 * mask.unsqueeze(-1)).sum(dim=1)
        denominator = mask.unsqueeze(-1).sum(dim=1).clamp(min=1)
        average = numerator / denominator

        return self.net(average)

    def __str__(self) -> str:
        return MODEL_NAME
