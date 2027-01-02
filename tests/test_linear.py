import pytest
import torch

from src.data.preprocessor import Preprocessor
from src.data.vocabulary import PAD_ID
from src.models.linear import Linear


@pytest.fixture
def model(texts):
    preprocessor = Preprocessor(min_freq=1).build_vocabulary(texts)
    return Linear(n_classes=4, preprocessor=preprocessor).eval()


def test_logits_use_word_counts(model):
    weight, bias = model.net.weight, model.net.bias
    expected = 2 * weight[:, 2] + weight[:, 3] + bias

    torch.testing.assert_close(
        model(torch.tensor([[2, 3, 2]])), expected.unsqueeze(0))


def test_padding_does_not_change_logits(model):
    short = torch.tensor([[2, 3, 4]])
    padded = torch.tensor([[2, 3, 4] + [PAD_ID] * 97])

    torch.testing.assert_close(model(short), model(padded))


def test_word_order_does_not_change_logits(model):
    torch.testing.assert_close(
        model(torch.tensor([[2, 3, 4]])), model(torch.tensor([[4, 2, 3]])))


def test_batched_rows_match_single_rows(model):
    batch = torch.tensor([[2, 3, 4], [5, PAD_ID, PAD_ID]])
    logits = model(batch)

    assert logits.shape == (2, 4)
    torch.testing.assert_close(logits[1:], model(torch.tensor([[5]])))


def test_init_without_vocabulary_raises():
    with pytest.raises(ValueError, match="Build the vocabulary"):
        Linear(n_classes=4, preprocessor=Preprocessor())
