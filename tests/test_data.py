"""Dataset tests (need network on first run) + split tests (offline)."""
import numpy as np
import pytest

from src.helper import export_json
from src.split import read_split, split_indices

N_CLASSES = 101
N_IMAGES = 8677


# ---- Real dataset (downloads Caltech-101) ----------------------------------

def test_dataset_should_not_be_empty(caltech_datasets):
    data_train, data_eval = caltech_datasets
    assert len(data_train) > 0
    assert len(data_eval) > 0


def test_dataset_labels_contains_101_categories(caltech_datasets):
    data_train, data_eval = caltech_datasets
    assert len(data_train.categories) == N_CLASSES
    assert len(data_eval.categories) == N_CLASSES


def test_dataset_should_have_expected_images(caltech_datasets):
    data_train, data_eval = caltech_datasets
    assert len(data_train) == N_IMAGES
    assert len(data_eval) == N_IMAGES
    assert len(data_train.y) == N_IMAGES
    assert len(data_eval.y) == N_IMAGES


def test_train_and_eval_datasets_have_matching_order_and_labels(caltech_datasets):
    # The split applies the SAME indices to both datasets, so they must agree.
    data_train, data_eval = caltech_datasets
    assert data_train.categories == data_eval.categories
    np.testing.assert_array_equal(data_train.y, data_eval.y)


def test_train_and_eval_transforms_return_expected_image_shape(caltech_datasets):
    import torch
    data_train, data_eval = caltech_datasets

    for data in (data_train, data_eval):
        image, _ = data[0]
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 224, 224)
        assert image.dtype == torch.float32
        assert torch.isfinite(image).all()


# ---- Split logic (no network) ----------------------------------------------

@pytest.fixture
def labels():
    # 5 classes with different sizes (imbalanced, like Caltech-101).
    return np.repeat(np.arange(5), [40, 30, 20, 20, 10])


def _split(labels, seed=1):
    return split_indices(labels=labels, val_split=0.15, test_split=0.15, seed=seed)


def test_split_covers_every_image_exactly_once(labels):
    idx = _split(labels)
    all_idx = np.concatenate([idx["train"], idx["val"], idx["test"]])
    assert sorted(all_idx) == list(range(len(labels)))


def test_split_is_stratified(labels):
    idx = _split(labels)
    for name, part in idx.items():
        # every class must appear in every subset
        assert set(labels[part]) == set(range(5)), name


def test_split_is_deterministic_for_same_seed(labels):
    a, b = _split(labels, seed=7), _split(labels, seed=7)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_read_split_round_trip(tmp_path, labels):
    idx = _split(labels)
    export_json(tmp_path / "split.json", {k: v.tolist() for k, v in idx.items()})
    loaded = read_split(tmp_path / "split.json", n_images=len(labels))
    np.testing.assert_array_equal(loaded["test"], idx["test"])


def test_read_split_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_split(tmp_path / "nope.json", n_images=10)


def test_read_split_rejects_overlap_and_out_of_range(tmp_path):
    # image 0 appears twice, image 2 never appears
    export_json(tmp_path / "dup.json", {"train": [0, 1], "val": [0], "test": [3]})
    with pytest.raises(ValueError, match="exactly once"):
        read_split(tmp_path / "dup.json", n_images=4)

    # index 9 does not exist in a 4-image dataset
    export_json(tmp_path / "range.json", {"train": [0, 1], "val": [2], "test": [9]})
    with pytest.raises(ValueError):
        read_split(tmp_path / "range.json", n_images=4)
