import numpy as np
import pandas as pd
import pytest
from pandas.api.types import is_integer_dtype, is_string_dtype

from src.data.clean import (
    clean_text, deduplicate, drop_near_deduplicate, drop_train_test_overlap,
)
from src.data.pipeline import CLASS_NAMES, COLUMNS, check_frames
from src.data.split import split_indices

N_TRAIN, N_TEST = 111_153, 7_559

OIL = "Oil prices surge as supply fears grip global markets"
TEAM = "Champions clinch the title after dramatic overtime victory"


def frame(*texts):
    return pd.DataFrame({"text": list(texts), "label": [0] * len(texts)})


def good_frame(prefix):
    return pd.DataFrame({"text": [f"{prefix}{i}" for i in range(4)],
                         "label": [0, 1, 2, 3]})


@pytest.mark.parametrize("raw, expected", [
    ("Newsday #146;s report", "Newsday \u2019s report"),
    ("again #151; this time", "again \u2014 this time"),
    ("BOSTON #x2014; If", "BOSTON \u2014 If"),
    ("it#39;s", "it's"),
    ("AT&amp;T", "AT&T"),
    ("a <b>bold</b> move", "a bold move"),
    ("back\\slash  and\n space ", "back slash and space"),
])
def test_clean_text_fixes_artifacts(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_keeps_case_and_plain_numbers():
    assert clean_text("The #1 Seed") == "The #1 Seed"


def test_deduplicate_ignores_case_and_keeps_first():
    out = deduplicate(frame(OIL, OIL.upper(), TEAM))
    assert out["text"].tolist() == [OIL, TEAM]


def test_near_duplicate_keeps_first_of_group():
    out = drop_near_deduplicate(frame(OIL, TEAM, OIL + " !"))
    assert out["text"].tolist() == [OIL, TEAM]


def test_train_rows_matching_test_are_dropped():
    other = "Scientists discover distant planet orbiting young star"
    out = drop_train_test_overlap(
        frame(OIL.upper(), TEAM + " .", other), frame(OIL, TEAM))
    assert out["text"].tolist() == [other]


# ---- shapes, sizes, types (real data) ----

def test_frames_shapes_and_dtypes(data):
    for df, size in zip(data, (N_TRAIN, N_TEST)):
        assert df.shape == (size, 2)
        assert list(df.columns) == COLUMNS
        assert is_string_dtype(df["text"])
        assert is_integer_dtype(df["label"])
        assert set(df["label"]) == set(range(len(CLASS_NAMES)))
        assert df.notna().all().all()


def test_split_sizes_types_and_class_proportions(data):
    train, test = data
    idx = split_indices(data_train=train, data_test=test,
                        val_split=0.15, seed=76)

    assert all(is_integer_dtype(v) and v.ndim == 1 for v in idx.values())
    assert len(idx["train"]) + len(idx["val"]) == len(train)
    assert len(idx["val"]) == int(np.ceil(0.15 * len(train)))
    assert len(idx["test"]) == len(test)

    overall = train["label"].value_counts(normalize=True).sort_index()
    val = train["label"].iloc[idx["val"]].value_counts(
        normalize=True).sort_index()
    np.testing.assert_allclose(val, overall, atol=0.001)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_split_rejects_bad_fraction(fraction):
    df = good_frame("a")
    with pytest.raises(ValueError, match="val_split"):
        split_indices(data_train=df, data_test=df,
                      val_split=fraction, seed=0)


@pytest.mark.parametrize("column, value, message", [
    ("text", None, "missing"),
    ("text", "   ", "empty"),
    ("label", 9, "labels"),
    ("text", "TRAIN1", "duplicate"),
    ("text", "TEST0", "also appear"),
])
def test_check_frames_rejects_bad_train(column, value, message):
    train = good_frame("train")
    train.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        check_frames(train, good_frame("test"))
