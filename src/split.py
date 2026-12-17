import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

SPLIT_KEYS = ("train", "val", "test")


@dataclass(frozen=True)
class DataSplit:
    train: Subset | None
    val: Subset
    test: Subset
    class_names: list[str]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def split_indices(*, labels, val_split: float, test_split: float, seed: int):
    """Stratified split: every class keeps the same share in train/val/test.

    Stratified matters here because Caltech-101 is imbalanced (40 to 800
    images per class); a random split could leave a small class out of test.
    """
    labels = np.asarray(labels)
    indices = np.arange(len(labels))

    # Step 1: cut the test set off.
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_split,
        random_state=seed,
        stratify=labels,
    )

    # Step 2: cut validation from what is left. Its size is a fraction of the
    # REMAINING images, so we rescale: 0.15 / (1 - 0.15) of the 85% left.
    val_fraction = val_split / (1 - test_split)

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_fraction,
        random_state=seed,
        stratify=labels[train_val_idx],
    )

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def read_split(path, n_images):
    """Read split.json and check it is valid for this dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; create it with: python -m src.main split --out {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    idx = {k: np.asarray(raw[k], dtype=np.int64) for k in SPLIT_KEYS}

    # Safety checks: every image must appear in exactly one subset.
    all_idx = np.concatenate([idx[k] for k in SPLIT_KEYS])
    if len(all_idx) != n_images or len(np.unique(all_idx)) != n_images:
        raise ValueError("split must cover every image exactly once")
    if all_idx.min() < 0 or all_idx.max() >= n_images:
        raise ValueError("split has indices outside the dataset")

    return idx


def split_train_val_test(*, data_train, data_eval, split_path) -> DataSplit:
    """Cut the datasets into subsets using split.json.

    Two dataset objects hold the SAME images in the SAME order:
      - data_train: augmentation transform  -> used for the train subset
      - data_eval:  deterministic transform -> used for val and test
    The same indices are applied to both, so no image leaks between subsets.
    """
    idx = read_split(split_path, n_images=len(data_eval))

    return DataSplit(
        train=Subset(data_train, idx["train"]
                     ) if data_train is not None else None,
        val=Subset(data_eval, idx["val"]),
        test=Subset(data_eval, idx["test"]),
        class_names=list(data_eval.categories),
    )
