import pandas as pd

from src.data.download import get_dataset_paths

DATASET_ROOT = "./datasets"

paths = get_dataset_paths(DATASET_ROOT)
train = pd.read_parquet(paths["train"])
test = pd.read_parquet(paths["test"])

# For duplicate entries
print("duplicates in train:", train.duplicated(subset="text").sum())
print("duplicates in test: ", test.duplicated(subset="text").sum())
print("test texts also in train:", test["text"].isin(set(train["text"])).sum())
