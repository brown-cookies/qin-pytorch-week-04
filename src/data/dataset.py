import pandas as pd
from torch.utils.data import Dataset

from src.data.pipeline import CLASS_NAMES


class AGNewsDataset(Dataset):
    """One AG News frame: data_train (cut into train and val) or data_test (used whole)."""

    def __init__(self, frame: pd.DataFrame):
        self.texts = frame["text"].tolist()
        self.labels = frame["label"].tolist()
        self.class_names = list(CLASS_NAMES)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]
