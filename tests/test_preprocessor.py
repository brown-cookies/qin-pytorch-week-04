import pytest
import torch

from src.data.preprocessor import Preprocessor
from src.data.tokenizer import word_level_tokenizer
from src.data.vocabulary import UNK_ID


@pytest.fixture
def preprocessor(texts):
    return Preprocessor(min_freq=1, max_length=50).build_vocabulary(texts)


def test_roundtrip_through_real_file(preprocessor, tmp_path, texts):
    path = tmp_path / "preprocessor.pt"
    torch.save({"preprocessor": preprocessor.to_dict()}, path)
    loaded = torch.load(path, weights_only=True)
    rebuilt = Preprocessor.from_dict(loaded["preprocessor"])

    assert rebuilt.min_freq == 1
    assert rebuilt.max_length == 50
    assert rebuilt.to_dict() == preprocessor.to_dict()

    for text in texts + ["Unseen words about OIL, prices!"]:
        assert rebuilt.transform(text) == preprocessor.transform(text)


def test_build_vocabulary_returns_self(texts):
    preprocessor = Preprocessor(min_freq=2)

    assert preprocessor.build_vocabulary(texts) is preprocessor


def test_build_vocabulary_accepts_a_generator(preprocessor, texts):
    from_generator = Preprocessor(min_freq=1, max_length=50)
    from_generator.build_vocabulary(text for text in texts)

    assert from_generator.to_dict() == preprocessor.to_dict()


def test_transform_returns_one_id_per_token(preprocessor, texts):
    text = texts[0]
    ids = preprocessor.transform(text)

    assert len(ids) == len(word_level_tokenizer(text))
    assert UNK_ID not in ids


def test_transform_ignores_case(preprocessor):
    assert preprocessor.transform("OIL Prices") == preprocessor.transform(
        "oil prices")


def test_transform_maps_unknown_words_to_unk(preprocessor):
    ids = preprocessor.transform("oil zebra")

    assert ids[0] != UNK_ID
    assert ids[1] == UNK_ID


def test_transform_empty_text_returns_empty_list(preprocessor):
    assert preprocessor.transform("") == []


def test_transform_does_not_grow_the_vocabulary(preprocessor):
    before = preprocessor.to_dict()
    preprocessor.transform("completely unseen zebra words")

    assert preprocessor.to_dict() == before


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError, match="build_vocabulary"):
        Preprocessor().transform("oil prices")


def test_to_dict_before_fit_raises():
    with pytest.raises(RuntimeError, match="nothing to save"):
        Preprocessor().to_dict()


def test_default_settings():
    preprocessor = Preprocessor()

    assert preprocessor.min_freq == 2
    assert preprocessor.max_length == 100
    assert preprocessor.vocabulary is None


def test_fit_and_transform_use_the_same_tokenization():
    preprocessor = Preprocessor(min_freq=1).build_vocabulary(
        ["Rates rise, again!"])

    assert UNK_ID not in preprocessor.transform("RATES, rise!")


def test_assigned_tokenizer_is_used_for_fit_and_transform():
    preprocessor = Preprocessor(min_freq=1)
    preprocessor.tokenizer = str.split
    preprocessor.build_vocabulary(["Oil, prices"])

    assert UNK_ID not in preprocessor.transform("Oil, prices")
    assert preprocessor.transform("oil") == [UNK_ID]


def test_transform_keeps_order_and_repeats(preprocessor):
    oil, prices = preprocessor.transform("oil prices")

    assert preprocessor.transform("prices oil prices") == [prices, oil, prices]


def test_transform_does_not_truncate(texts):
    """Cutting to max_length is the collate function's job."""
    preprocessor = Preprocessor(
        min_freq=1, max_length=3).build_vocabulary(texts)

    assert len(preprocessor.transform(texts[0])) > 3


def test_refit_replaces_the_old_vocabulary():
    preprocessor = Preprocessor(min_freq=1).build_vocabulary(["alpha"])
    preprocessor.build_vocabulary(["beta"])

    assert preprocessor.transform("alpha") == [UNK_ID]


def test_saved_data_has_the_expected_keys(preprocessor):
    assert set(preprocessor.to_dict()) == {
        "min_freq", "max_length", "vocabulary"}


def test_editing_saved_data_does_not_change_the_preprocessor(preprocessor, texts):
    before = preprocessor.transform(texts[0])
    preprocessor.to_dict()["vocabulary"]["tokens"].clear()

    assert preprocessor.transform(texts[0]) == before


@pytest.mark.parametrize("key", ["min_freq", "max_length", "vocabulary"])
def test_from_dict_rejects_missing_key(preprocessor, key):
    saved = preprocessor.to_dict()
    del saved[key]

    with pytest.raises(KeyError, match=key):
        Preprocessor.from_dict(saved)
