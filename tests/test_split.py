import json
from pathlib import Path

import numpy as np
import pytest
import requests

from src.config import Config
from src.data import pipeline
from src.data.pipeline import CLASS_NAMES, check_frames, load_data
from src.data.split import read_split, split_indices, split_train_val_test
from src.helper import export_json
from src.main import main

CFG = Config()

N_TRAIN, N_TEST = 111_153, 7_559


@pytest.fixture(scope="module")
def real_data():
    """The pinned, hash-checked AG News files (downloaded once, then cached)."""
    try:
        return load_data("./datasets")
    except requests.exceptions.RequestException as e:
        pytest.skip(f"AG News could not be downloaded: {e}")


def _split(real_data, seed=CFG.split_seed):
    data_train, data_test = real_data
    return split_indices(
        data_train=data_train, data_test=data_test,
        val_split=CFG.val_size_split, seed=seed)


def _write(path, idx):
    export_json(path, {k: np.asarray(v).tolist() for k, v in idx.items()})


def _texts(subset):
    return {subset.dataset.texts[i] for i in subset.indices}


def test_real_data_has_the_expected_shape(real_data):
    train, test = real_data
    assert (len(train), len(test)) == (N_TRAIN, N_TEST)
    assert sorted(train["label"].unique()) == list(range(len(CLASS_NAMES)))


def test_load_data_runs_check_frames(monkeypatch, real_data):
    """Clean data passes either way, so spy on the call itself."""
    calls = []
    monkeypatch.setattr(pipeline, "check_frames", lambda *a: calls.append(a))
    load_data("./datasets")
    assert len(calls) == 1


def test_a_train_text_injected_into_real_test_is_rejected(real_data):
    train, test = real_data
    test = test.copy()
    test.loc[0, "text"] = train.loc[0, "text"]

    with pytest.raises(ValueError, match="also appear in train"):
        check_frames(train, test)


def test_a_duplicate_injected_into_real_train_is_rejected(real_data):
    train, test = real_data
    train = train.copy()
    train.loc[1, "text"] = train.loc[0, "text"]

    with pytest.raises(ValueError, match="duplicate texts"):
        check_frames(train, test)


def test_split_covers_every_real_row_exactly_once(real_data):
    train, test = real_data
    idx = _split(real_data)

    assert sorted(np.concatenate([idx["train"], idx["val"]])) == list(
        range(len(train)))
    assert sorted(idx["test"]) == list(range(len(test)))
    assert not set(idx["train"]) & set(idx["val"])


def test_split_is_deterministic_on_real_data(real_data):
    a, b = _split(real_data), _split(real_data)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_no_real_text_is_shared_between_final_subsets(tmp_path, real_data):
    _write(tmp_path / "split.json", _split(real_data))
    split = split_train_val_test(
        data=real_data, split_path=tmp_path / "split.json")

    train, val, test = _texts(split.train), _texts(
        split.val), _texts(split.test)
    assert not train & val and not train & test and not val & test


def test_split_command_is_repeatable_and_disjoint(tmp_path, real_data):
    first, second = tmp_path / "a" / "split.json", tmp_path / "split.json"

    assert main(["split", "--out", str(first)]) == 0
    assert main(["split", "--out", str(second)]) == 0

    assert first.read_text(
        encoding="utf-8") == second.read_text(encoding="utf-8")

    written = json.loads(first.read_text(encoding="utf-8"))
    assert set(written) == {"train", "val", "test"}

    train, val, test = (set(written[k]) for k in ("train", "val", "test"))

    assert len(train) == len(written["train"])
    assert len(val) == len(written["val"])
    assert train.isdisjoint(val)

    assert train | val == set(range(N_TRAIN))
    assert test == set(range(N_TEST))
    assert len(written["train"]) + len(written["val"]) == N_TRAIN
    assert len(written["test"]) == N_TEST


def test_local_split_json_fits_the_real_data(real_data):
    """Your actual split.json (git-ignored, so skipped where it is absent)."""
    if not Path(CFG.split_path).exists():
        pytest.skip(
            "no split.json here; run: python -m src.main split --out split.json"
        )

    train, test = real_data
    read_split(CFG.split_path, n_train=len(train), n_test=len(test))


def test_read_split_rejects_overlap_and_out_of_range(tmp_path):
    """Hand-written indices, no data needed."""
    export_json(tmp_path / "dup.json",
                {"train": [0, 1], "val": [0, 2], "test": [0, 1]})
    with pytest.raises(ValueError, match="exactly once"):
        read_split(tmp_path / "dup.json", n_train=4, n_test=2)

    export_json(tmp_path / "range.json",
                {"train": [0, 1], "val": [2, 9], "test": [0, 1]})
    with pytest.raises(ValueError):
        read_split(tmp_path / "range.json", n_train=4, n_test=2)
