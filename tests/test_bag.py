import pytest
import torch

from src.data.preprocessor import Preprocessor
from src.data.vocabulary import PAD_ID
from src.models.bag import Bag


@pytest.fixture
def model(texts):
    preprocessor = Preprocessor(min_freq=1).build_vocabulary(texts)
    return Bag(n_classes=4, preprocessor=preprocessor).eval()


def test_logits_use_the_average_embedding(model):
    average = model.embedding.weight[[2, 3, 2]].mean(dim=0, keepdim=True)

    torch.testing.assert_close(
        model(torch.tensor([[2, 3, 2]])), model.net(average))


def test_padding_does_not_change_logits(model):
    short = torch.tensor([[2, 3, 4]])
    padded = torch.tensor([[2, 3, 4] + [PAD_ID] * 97])

    torch.testing.assert_close(model(short), model(padded))


def test_word_order_does_not_change_logits(model):
    torch.testing.assert_close(
        model(torch.tensor([[2, 3, 4]])), model(torch.tensor([[4, 2, 3]])))


def test_all_padding_row_gives_finite_logits(model):
    logits = model(torch.tensor([[PAD_ID, PAD_ID]]))

    assert logits.shape == (1, 4)
    assert torch.isfinite(logits).all()


def test_init_without_vocabulary_raises():
    with pytest.raises(ValueError, match="Build the vocabulary"):
        Bag(n_classes=4, preprocessor=Preprocessor())
