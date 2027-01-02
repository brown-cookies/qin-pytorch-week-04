import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.data.clean import (
    NEAR_DUP_THRESHOLD,
    clean_text,
    deduplicate,
    drop_near_deduplicate,
    drop_train_test_overlap,
)
from src.data.download import get_dataset_paths
from src.data.pipeline import _build

DATASET_ROOT = "./datasets"


def stage_sizes(raw_train: pd.DataFrame, raw_test: pd.DataFrame) -> dict:
    """Row counts after each pipeline stage, plus the final frames."""
    train, test = raw_train.copy(), raw_test.copy()
    train["text"] = train["text"].map(clean_text)
    test["text"] = test["text"].map(clean_text)

    sizes = {"raw train": len(train), "raw test": len(test)}

    test_keys = set(test["text"].str.casefold())
    exact = int(train["text"].str.casefold().isin(test_keys).sum())
    train = drop_train_test_overlap(train, test)
    sizes["train rows removed: exact copy of a test text"] = exact
    sizes["train rows removed: near-copy of a test text"] = (
        sizes["raw train"] - len(train) - exact)

    before = len(train)
    train = deduplicate(train)
    sizes["train rows removed: exact duplicate of a train row"] = before - \
        len(train)

    before = len(train)
    train = drop_near_deduplicate(train)
    sizes["train rows removed: near-duplicate of a train row"] = before - \
        len(train)

    sizes["final train"] = len(train)
    sizes["final test"] = len(test)

    return {"sizes": sizes, "train": train, "test": test}


def _closest_other(x) -> np.ndarray:
    nn = NearestNeighbors(
        n_neighbors=2, metric="cosine",
        algorithm="brute", n_jobs=-1
    ).fit(x)
    distance, _ = nn.kneighbors(x)

    return 1 - distance[:, 1]


def leftover_counts(train: pd.DataFrame, test: pd.DataFrame, threshold: float = NEAR_DUP_THRESHOLD) -> dict:
    """Rows that still have a close partner. One TF-IDF fit on train + test."""
    tfidf = TfidfVectorizer(stop_words="english").fit(
        pd.concat([train["text"], test["text"]])
    )
    x_train, x_test = tfidf.transform(
        train["text"]), tfidf.transform(test["text"]
    )

    nn = NearestNeighbors(
        n_neighbors=1, metric="cosine",
        algorithm="brute", n_jobs=-1
    ).fit(x_train)
    distance, _ = nn.kneighbors(x_test)

    return {
        "exact duplicates inside train (ignoring case)":
            int(train["text"].str.casefold().duplicated().sum()),
        "exact duplicates inside test (ignoring case)":
            int(test["text"].str.casefold().duplicated().sum()),
        "test texts also in train (ignoring case)":
            int(test["text"].str.casefold().isin(
                set(train["text"].str.casefold())).sum()),
        f"train rows with a near-duplicate (cosine >= {threshold})":
            int((_closest_other(x_train) >= threshold).sum()),
        f"test rows with a near-duplicate (cosine >= {threshold})":
            int((_closest_other(x_test) >= threshold).sum()),
        f"test rows close to a train row (cosine >= {threshold})":
            int(((1 - distance[:, 0]) >= threshold).sum()),
    }


def print_table(title: str, rows: dict) -> None:
    print(f"\n{title}\n")
    print("| Check | Rows |\n|---|---:|")
    for name, n in rows.items():
        print(f"| {name} | {n:,} |")


def main() -> None:
    paths = get_dataset_paths(DATASET_ROOT)
    raw_train = pd.read_parquet(paths["train"])
    raw_test = pd.read_parquet(paths["test"])

    print("Running the pipeline stage by stage...", flush=True)
    result = stage_sizes(raw_train, raw_test)
    print_table("PIPELINE (what was removed)", result["sizes"])

    # the table above must describe the same data that src/ builds
    train, test = _build(paths)
    if not (result["train"].equals(train) and result["test"].equals(test)):
        raise SystemExit("audit steps differ from _build(); update stage_sizes()")

    print("\nChecking the cleaned data, this takes a few minutes...", flush=True)
    print_table("AFTER CLEANING (what is left)",
                leftover_counts(train, test))


if __name__ == "__main__":
    main()
