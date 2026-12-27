import pytest
import torch

from src.data.preprocessor import Preprocessor
from src.data.vocabulary import PAD_ID
from src.models.transformer import Transformer, scaled_dot_product_attention


@pytest.fixture
def model(texts):
    preprocessor = Preprocessor(min_freq=1).build_vocabulary(texts)
    return Transformer(n_classes=4, preprocessor=preprocessor).eval()
