import pytest

from src.data.pipeline import load_data

DATASET_ROOT = "./datasets"


@pytest.fixture()
def data():
    return load_data(DATASET_ROOT)


@pytest.fixture()
def texts():
    return [
        "Oil prices rise as supply fears grow",
        "Oil prices fall as demand fears grow",
        "STOCKS rise as oil prices fall",
        "Team wins the championship after overtime",
        "Team loses the final after overtime",
        "New chip makes phones faster",
        "New chip makes laptops faster",
        "Stocks fall as demand grows",
        "Parliament passes the budget",
        "Scientists discover new planet",
    ]
