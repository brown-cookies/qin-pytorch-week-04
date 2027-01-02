import pytest
import torch
from torch import nn

from src.data.preprocessor import Preprocessor
from src.data.vocabulary import PAD_ID
from src.models.transformer import Transformer, scaled_dot_product_attention


@pytest.fixture
def model(texts):
    preprocessor = Preprocessor(min_freq=1).build_vocabulary(texts)
    return Transformer(n_classes=4, preprocessor=preprocessor).eval()


def test_logits_have_one_row_per_text(model):
    logits = model(torch.tensor([[2, 3, 4], [5, 6, 7]]))

    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()


def test_word_order_changes_logits(model):
    with torch.no_grad():
        original = model(torch.tensor([[2, 3, 4]]))
        shuffled = model(torch.tensor([[4, 2, 3]]))

    assert not torch.allclose(original, shuffled)


def test_init_without_vocabulary_raises():
    with pytest.raises(ValueError, match="Build the vocabulary"):
        Transformer(n_classes=4, preprocessor=Preprocessor())


def test_custom_attention_matches_torch():
    torch.manual_seed(127)

    mask = torch.tensor([True, True, True, True, False, False])
    query = torch.randn((6, 6, 16))
    value = torch.randn((6, 6, 16))
    key = torch.randn((6, 6, 16))

    my_attention = scaled_dot_product_attention(mask, query, key, value)
    torch_attention = nn.functional.scaled_dot_product_attention(query, key, value, mask)

    gap = (my_attention - torch_attention).abs().max().item()
    print(f"max abs gap: {gap:.2e}")

    assert torch.allclose(my_attention, torch_attention, rtol=0.0, atol=1e-6)


def test_padding_does_not_change_logits(model):
    short = torch.tensor([[2, 3, 4]])
    padded = torch.tensor([[2, 3, 4] + [PAD_ID] * 97])

    torch.testing.assert_close(model(short), model(padded))


def test_all_padding_row_gives_finite_logits(model):
    logits = model(torch.tensor([[PAD_ID, PAD_ID]]))

    assert logits.shape == (1, 4)
    assert torch.isfinite(logits).all()
