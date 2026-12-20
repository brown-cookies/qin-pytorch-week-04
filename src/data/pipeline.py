import pandas as pd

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
    """Return (train_df, test_df): the official AG News train and test sets."""
    paths = get_dataset_paths(root)

    train = pd.read_parquet(paths["train"])
    test = pd.read_parquet(paths["test"])

    check_frames(train, test)

    return train, test
