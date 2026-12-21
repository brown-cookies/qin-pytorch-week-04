"""Text cleaning, exact deduplication and near deduplication."""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

NEAR_DUP_THRESHOLD = 0.9

_NUMERIC_ENTITY = re.compile(r"&?#(\d{2,3});")
_NAMED_ENTITY = re.compile(r"&?\b(lt|gt|amp|quot|apos|nbsp|nsbp);")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>\n]*>")
_BACKSLASH = re.compile(r"\\+")
_SPACES = re.compile(r"\s+")
_NAMED = {"lt": "<", "gt": ">", "amp": "&", "quot": '"', "apos": "'",
          "nbsp": " ", "nsbp": " "}


def _numeric_entity(match: re.Match) -> str:
    code = int(match.group(1))
    return chr(code) if 32 <= code <= 126 else match.group(0)


def clean_text(text: str) -> str:
    """Fix dataset artifacts. Does not lowercase."""
    text = unicodedata.normalize("NFKC", text)
    text = _NUMERIC_ENTITY.sub(_numeric_entity, text)
    text = _NAMED_ENTITY.sub(lambda m: _NAMED[m.group(1)], text)
    text = _HTML_TAG.sub(" ", text)
    text = _BACKSLASH.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated texts (ignoring case), keeping the first."""
    keep = ~df["text"].str.casefold().duplicated()
    return df[keep].reset_index(drop=True)


def drop_near_deduplicate(df: pd.DataFrame, threshold: float = NEAR_DUP_THRESHOLD) -> pd.DataFrame:
    """Drop texts too similar to an earlier kept text; the first of each group stays."""
    x = TfidfVectorizer(stop_words="english").fit_transform(df["text"])
    nn = NearestNeighbors(radius=1 - threshold, metric="cosine",
                          algorithm="brute", n_jobs=-1).fit(x)
    neighbors = nn.radius_neighbors(x, return_distance=False)

    keep = np.ones(len(df), bool)
    for row, close in enumerate(neighbors):
        if any(keep[i] for i in close if i < row):
            keep[row] = False

    return df[keep].reset_index(drop=True)


def drop_train_test_overlap(train, test, threshold=NEAR_DUP_THRESHOLD):
    """Drop train rows that duplicate or nearly duplicate any test row."""
    seen = set(test["text"].str.casefold())
    train = train[~train["text"].str.casefold().isin(seen)
                  ].reset_index(drop=True)

    tfidf = TfidfVectorizer(stop_words="english").fit(
        pd.concat([train["text"], test["text"]]))
    nn = NearestNeighbors(n_neighbors=1, metric="cosine",
                          algorithm="brute", n_jobs=-1).fit(tfidf.transform(test["text"]))
    dist, _ = nn.kneighbors(tfidf.transform(train["text"]))

    return train[dist[:, 0] > 1 - threshold].reset_index(drop=True)
