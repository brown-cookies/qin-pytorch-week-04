import pytest

from src.data.preprocessor import Preprocessor
from src.data.vocabulary import PAD_ID, UNK_ID
from src.loader import _collate


@pytest.fixture
def preprocessor(texts):
    return Preprocessor(min_freq=1, max_length=100).build_vocabulary(texts)


def test_collate_should_truncate_at_max_length(texts):
    preprocessor = Preprocessor(
        min_freq=1, max_length=7).build_vocabulary(texts)

    exact = texts[0]
    one_over = texts[0] + " oil"

    X, _ = _collate([(exact, 0), (one_over, 1)], preprocessor)

    assert X.shape == (2, 7)
    assert X[0].tolist() == preprocessor.transform(exact)
    assert X[1].tolist() == preprocessor.transform(one_over)[:7]


def test_collate_should_truncate_from_the_end(texts):
    preprocessor = Preprocessor(
        min_freq=1, max_length=3).build_vocabulary(texts)
    full = preprocessor.transform(texts[0])

    X, _ = _collate([(texts[0], 0), (texts[1], 1)], preprocessor)

    assert X.shape == (2, 3)
    assert X[0].tolist() == full[:3]
    assert X[1].tolist() == preprocessor.transform(texts[1])[:3]
    assert PAD_ID not in X.flatten().tolist()


def test_collate_should_pad_empty_text(texts, preprocessor):
    X, _ = _collate([("", 0), (texts[8], 1)], preprocessor)

    assert X[0].tolist() == [PAD_ID] * 4
    assert X[1].tolist() == preprocessor.transform(texts[8])


def test_collate_empty_texts_shoud_keep_one_column(preprocessor):
    X, _ = _collate([("", 0), ("   ", 1)], preprocessor)

    assert X.tolist() == [[PAD_ID], [PAD_ID]]


def test_collate_should_map_unseen_words_to_unk(preprocessor, texts):
    X, _ = _collate([("zebra giraffe", 0), (texts[8], 1)], preprocessor)

    assert X[0].tolist() == [UNK_ID, UNK_ID, PAD_ID, PAD_ID]


def test_collate_should_keep_labels_with_their_rows(texts):
    preprocessor = Preprocessor(
        min_freq=1, max_length=5).build_vocabulary(texts)
    batch = [(texts[8], 3), (texts[0], 1), ("oil", 2)]

    X, y = _collate(batch, preprocessor)

    assert y.tolist() == [3, 1, 2]

    for row, (text, _) in zip(X.tolist(), batch):
        ids = preprocessor.transform(text)[:5]
        assert row == ids + [PAD_ID] * (5 - len(ids))
