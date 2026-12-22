import hashlib
import inspect
import shutil
from pathlib import Path

import pandas as pd

from src.data import clean as clean_module
from src.data.clean import (
    NEAR_DUP_THRESHOLD, clean_text, deduplicate, drop_near_deduplicate,
    drop_train_test_overlap,
)
from src.data.download import DATASET_DIRNAME, FILES, get_dataset_paths


CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
COLUMNS = ["text", "label"]

CACHE_VERSION = 3
CACHE_PREFIX = "clean-"


def _build(paths):
    """The slow part: clean, remove train/test overlap, dedupe."""
    train = pd.read_parquet(paths["train"])
    test = pd.read_parquet(paths["test"])

    train["text"] = train["text"].map(clean_text)
    test["text"] = test["text"].map(clean_text)

    train = drop_train_test_overlap(train, test)
    train = drop_near_deduplicate(deduplicate(train))

    test = drop_near_deduplicate(deduplicate(test))

    return train, test


def data_key() -> str:
    """Fingerprint of everything that decides what `load_data` returns."""
    h = hashlib.sha256()
    h.update(f"{CACHE_VERSION}:{NEAR_DUP_THRESHOLD}".encode())

    for split in ("train", "test"):
        h.update(FILES[split][1].encode())

    h.update(inspect.getsource(clean_module).encode())
    h.update(inspect.getsource(_build).encode())

    return h.hexdigest()[:16]


def _cache_dir(root) -> Path:
    return Path(root) / DATASET_DIRNAME / f"{CACHE_PREFIX}{data_key()}"


def _write_cache(cache: Path, train, test) -> None:
    """Write both frames to a temporary folder, then rename it into place."""
    tmp = cache.with_name(cache.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    train.to_parquet(tmp / "train.parquet", index=False)
    test.to_parquet(tmp / "test.parquet", index=False)

    tmp.rename(cache)

    for old in cache.parent.glob(f"{CACHE_PREFIX}*"):
        if old != cache:
            shutil.rmtree(old, ignore_errors=True)


def check_frames(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Fail loudly if the data is not what the rest of the code assumes."""
    for name, df in (("train", train), ("test", test)):
        if list(df.columns) != COLUMNS:
            raise ValueError(
                f"{name}: columns must be {COLUMNS}, got {list(df.columns)}"
            )

        if df.isna().any().any():
            raise ValueError(f"{name}: has missing values")

        if (df["text"].str.strip() == "").any():
            raise ValueError(f"{name}: has empty text")

        found = sorted(df["label"].unique().tolist())
        if found != list(range(len(CLASS_NAMES))):
            raise ValueError(
                f"{name}: labels must be exactly 0..{len(CLASS_NAMES) - 1} "
                f"with every class present, found {found}"
            )

        if df["text"].str.casefold().duplicated().any():
            raise ValueError(f"{name}: has duplicate texts")

    if test["text"].str.casefold().isin(set(train["text"].str.casefold())).any():
        raise ValueError("some test texts also appear in train")


def load_data(root):
    """Return (train_df, test_df): the official AG News sets, cleaned."""
    cache = _cache_dir(root)

    if (cache / "train.parquet").exists() and (cache / "test.parquet").exists():
        train = pd.read_parquet(cache / "train.parquet")
        test = pd.read_parquet(cache / "test.parquet")
    else:
        train, test = _build(get_dataset_paths(root))
        _write_cache(cache, train, test)

    check_frames(train, test)

    return train, test
