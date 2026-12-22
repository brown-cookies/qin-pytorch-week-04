import pytest
import torch

from src.data.vocabulary import (
    PAD, PAD_ID, UNK, UNK_ID, SPECIALS,
    Vocabulary, build_vocabulary
)

TEXTS = [
    "Oil prices rise as supply fears grow",
    "Oil prices fall as demand fears grow",
    "STOCKS rise as oil prices fall",
    "Team wins the championship after overtime",
    "Team loses the final after overtime",
    "New chip makes phones faster",
    "New chip makes laptops faster",
    "Stocks fall as demand grows",
    "Parliament passes the budget",
    "Scientists discover new planet",
]


def tokenizer(text: str):
    return text.split()


@pytest.fixture
def vocab():
    return build_vocabulary(TEXTS, tokenizer, min_freq=1)


def test_roundtrip_through_real_file(vocab, tmp_path):
    path = tmp_path / "vocab.pt"
    torch.save({"vocab": vocab.to_dict()}, path)
    loaded = torch.load(path, weights_only=True)
    rebuilt = Vocabulary.from_dict(loaded["vocab"])

    assert len(rebuilt) == len(vocab)

    for idx in range(len(vocab)):
        token = vocab.id_to_token(idx)
        assert rebuilt.token_to_id(token) == vocab.token_to_id(token)

    sentence = TEXTS[1].split()
    assert rebuilt.encode_tokens(sentence) == vocab.encode_tokens(sentence)

    unknown = ["the", "not_existing_word", "IN_the_TEXT"]
    assert rebuilt.encode_tokens(unknown) == vocab.encode_tokens(unknown)


def test_roundtrip_should_preserves_specials_and_unk(vocab, tmp_path):
    path = tmp_path / "vocab.pt"
    torch.save(vocab.to_dict(), path)
    rebuilt = Vocabulary.from_dict(torch.load(path, weights_only=True))

    assert rebuilt.id_to_token(0) == PAD
    assert rebuilt.id_to_token(1) == UNK

    assert rebuilt.token_to_id("nope_not_here") == UNK_ID


def test_build_vocabulary_should_raise_error_when_specials_not_in_front():
    bad = {"tokens": ["the", "cat", "sat"]}
    with pytest.raises(ValueError, match="specials"):
        Vocabulary.from_dict(bad)

    bad_order = {"tokens": [UNK, PAD, "the", "cat"]}
    with pytest.raises(ValueError, match="specials"):
        Vocabulary.from_dict(bad_order)

    partial = {"tokens": [PAD, "the", "cat"]}
    with pytest.raises(ValueError, match="specials"):
        Vocabulary.from_dict(partial)


def test_build_vocabulary_should_raise_error_with_duplicate_tokens():
    bad = {"tokens": SPECIALS + ["the", "cat", "the"]}
    with pytest.raises(ValueError, match="duplicate"):
        Vocabulary.from_dict(bad)

    bad_specials = {"tokens": SPECIALS + SPECIALS}
    with pytest.raises(ValueError, match="duplicate"):
        Vocabulary.from_dict(bad_specials)


def test_build_vocabulary_puts_specials_first_and_sorts_by_freq(vocab):
    assert vocab.id_to_token(0) == PAD
    assert vocab.id_to_token(1) == UNK

    assert vocab.token_to_id("as") == 2

    assert vocab.token_to_id("as") != UNK_ID


def test_build_vocabulary_min_freq_filters():
    texts = ["alpha alpha alpha beta gamma"]
    v = build_vocabulary(texts, tokenizer, min_freq=2)

    assert v.token_to_id("alpha") != UNK_ID
    assert v.token_to_id("beta") == UNK_ID
    assert v.token_to_id("gamma") == UNK_ID


def test_build_vocabulary_should_rejects_bad_min_freq():
    with pytest.raises(ValueError, match="min_freq"):
        build_vocabulary(TEXTS, tokenizer, min_freq=0)
