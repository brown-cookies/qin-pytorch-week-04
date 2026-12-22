import pytest

from src.data.pipeline import load_data

DATASET_ROOT = "./datasets"


@pytest.fixture()
def data():
    return load_data(DATASET_ROOT)
