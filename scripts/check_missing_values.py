import pandas as pd

from src.data.download import get_dataset_paths

DATASET_ROOT = "./datasets"

paths = get_dataset_paths(DATASET_ROOT)

train = pd.read_parquet(paths["train"])
test = pd.read_parquet(paths["test"])


def check_missing_values(df, name):
    print(f"{name.upper()} DATASET")

    missing = df.isna().sum()

    print("\nMissing values per column:")
    print(missing)

    print(f"\nTotal missing values: {missing.sum()}")

    missing_rows = df.isna().any(axis=1).sum()

    print(f"Rows with missing values: {missing_rows}")

    if "text" in df.columns:
        empty_texts = df["text"].dropna().str.strip().eq("").sum()
        print(f"Empty or whitespace-only texts: {empty_texts}")


check_missing_values(train, "train")
check_missing_values(test, "test")
