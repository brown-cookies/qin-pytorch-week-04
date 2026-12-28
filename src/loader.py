import functools as ft

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from src.data.vocabulary import PAD_ID


def _collate(batch, preprocessor):
    texts, labels = zip(*batch)
    token_ids = [preprocessor.transform(t) for t in texts]
    truncated_token_ids = [
        torch.tensor(t[:preprocessor.max_length], dtype=torch.long)
        for t in token_ids
    ]
    X = pad_sequence(truncated_token_ids, batch_first=True, padding_value=PAD_ID)

    if X.size(1) == 0:
        X = torch.full((len(texts), 1), PAD_ID, dtype=torch.long)

    return X, torch.tensor(labels, dtype=torch.long)


def make_loader(ds, *, batch_size, num_workers, shuffle, preprocessor, pin_memory=False):
    """Create one DataLoader."""
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
        shuffle=shuffle,
        collate_fn=ft.partial(_collate, preprocessor=preprocessor)
    )


def build_loaders(split, cfg, preprocessor):
    """(train_loader, val_loader, test_loader) for a DataSplit."""
    common = dict(
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        pin_memory=cfg.device == "cuda",
        preprocessor=preprocessor
    )
    return (
        make_loader(split.train, shuffle=True, **common),
        make_loader(split.val, shuffle=False, **common),
        make_loader(split.test, shuffle=False, **common),
    )
