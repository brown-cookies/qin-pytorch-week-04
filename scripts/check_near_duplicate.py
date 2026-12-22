import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.data.download import get_dataset_paths

DATASET_ROOT = "./datasets"
THRESHOLD = 0.9

paths = get_dataset_paths(DATASET_ROOT)
train = pd.read_parquet(paths["train"])
test = pd.read_parquet(paths["test"])

tfidf = TfidfVectorizer(stop_words="english")
tfidf.fit(pd.concat([train["text"], test["text"]]))
X_train = tfidf.transform(train["text"])
X_test = tfidf.transform(test["text"])


def knn(X, k):
    return NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1).fit(X)


def similarity_to_closest_other(X):
    distance, _ = knn(X, 2).kneighbors(X)
    return 1 - distance[:, 1]


distance, closest = knn(X_train, 1).kneighbors(X_test)
test_vs_train = 1 - distance[:, 0]

print("comparing train with itself, this takes a few minutes...", flush=True)
inside_train = similarity_to_closest_other(X_train)

print(f"\nrows with a near-duplicate (cosine >= {THRESHOLD})")
print("inside train:", (inside_train >= THRESHOLD).sum())
print("inside test: ", (similarity_to_closest_other(X_test) >= THRESHOLD).sum())
print("test rows close to a train row:", (test_vs_train >= THRESHOLD).sum())

print("\nclosest test/train pairs:")
for i in (-test_vs_train).argsort()[:3]:
    print(f"  {test_vs_train[i]:.2f}  test : {test['text'].iloc[i][:90]}")
    print(f"        train: {train['text'].iloc[closest[i, 0]][:90]}")
