import hashlib
from pathlib import Path

import requests

REPO = "fancyzhx/ag_news"
REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
BASE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data"

FILES = {
    "train": (
        "train-00000-of-00001.parquet",
        "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
    ),
    "test": (
        "test-00000-of-00001.parquet",
        "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
    ),
}

DATASET_DIRNAME = "ag_news"


def _sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    return h.hexdigest()


def _is_valid(path, expected):
    """True if the file exists and its hash is the pinned one."""
    return path.exists() and _sha256(path) == expected


def _download(url, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()

            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)

        actual = _sha256(tmp)

        if actual != expected:
            raise RuntimeError(
                f"Checksum mismatch for {dest.name}.\n"
                f"expected: {expected}\nactual:   {actual}"
            )

        tmp.replace(dest)

    finally:
        tmp.unlink(missing_ok=True)


def get_dataset_paths(root):
    """Return {"train": path, "test": path}, downloading missing or corrupt files first."""
    folder = Path(root) / DATASET_DIRNAME
    paths = {}

    for split, (name, sha256) in FILES.items():
        path = folder / name

        if not _is_valid(path, sha256):
            print(f"Downloading {name} ...")
            _download(f"{BASE_URL}/{name}", path, sha256)

        paths[split] = path

    return paths
