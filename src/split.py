import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

from src.data.dataset import AGNewsDataset

SPLIT_KEYS = ("train", "val", "test")


@dataclass(frozen=True)
class DataSplit:
    train: Subset
    val: Subset
    test: Subset
    class_names: list[str]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def _check_covers(indices, n_items, name):
    """`indices` must be every row 0..n_items-1, each exactly once."""
    if len(indices) != n_items or len(np.unique(indices)) != n_items:
        raise ValueError(f"split must cover every item of {name} exactly once")

    if n_items and (indices.min() < 0 or indices.max() >= n_items):
        raise ValueError(
            f"split has indices outside {name}; regenerate split.json with the split command")


def split_indices(*, data_train, data_test, val_split: float, seed: int):
    """Cut validation out of `data_train`; the test indices are all of `data_test`."""
    if len(data_train) == 0 or len(data_test) == 0:
        raise ValueError("data_train and data_test must not be empty")

    if not 0 < val_split < 1:
        raise ValueError(f"val_split must be between 0 and 1, got {val_split}")

    train_idx, val_idx = train_test_split(
        np.arange(len(data_train)),
        test_size=val_split,
        random_state=seed,
        stratify=data_train["label"].to_numpy(),
    )

    return {"train": train_idx, "val": val_idx, "test": np.arange(len(data_test))}


def read_split(path, n_train, n_test):
    """Read split.json and check it fits data_train (n_train rows) and data_test (n_test rows)."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; create it with: python -m src.main split --out {path}"
        )

    raw = json.loads(path.read_text(encoding="utf-8"))
    idx = {k: np.asarray(raw[k], dtype=np.int64) for k in SPLIT_KEYS}

    _check_covers(np.concatenate(
        [idx["train"], idx["val"]]), n_train, "data_train (train + val)")
    _check_covers(idx["test"], n_test, "data_test")

    return idx


def split_train_val_test(*, data, split_path) -> DataSplit:
    """Build train / val / test from what `load_data` returns."""
    data_train, data_test = data

    train_set = AGNewsDataset(data_train)
    test_set = AGNewsDataset(data_test)
    idx = read_split(split_path, n_train=len(train_set), n_test=len(test_set))

    return DataSplit(
        train=Subset(train_set, idx["train"]),
        val=Subset(train_set, idx["val"]),
        test=Subset(test_set, idx["test"]),
        class_names=list(train_set.class_names),
    )
