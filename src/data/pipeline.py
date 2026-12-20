import pandas as pd

from src.data.clean import clean_text, deduplicate, drop_near_deduplicate, drop_train_test_overlap
from src.data.download import get_dataset_paths


CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
COLUMNS = ["text", "label"]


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

        if df["text"].duplicated().any():
            raise ValueError(f"{name}: has duplicate texts")

    if test["text"].isin(set(train["text"])).any():
        raise ValueError("some test texts also appear in train")


def load_data(root):
    """Return (train_df, test_df): the official AG News sets"""
    paths = get_dataset_paths(root)

    train = pd.read_parquet(paths["train"])
    test = pd.read_parquet(paths["test"])

    train["text"] = train["text"].map(clean_text)
    test["text"] = test["text"].map(clean_text)

    train = drop_train_test_overlap(train, test)
    train = drop_near_deduplicate(deduplicate(train))

    test = drop_near_deduplicate(deduplicate(test))

    check_frames(train, test)

    return train, test
