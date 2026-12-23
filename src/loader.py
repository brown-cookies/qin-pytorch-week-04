import functools as ft

import torch
from torch.utils.data import DataLoader

from src.data.vocabulary import PAD_ID


def _get_max_width(token_ids):
    return max(1, max(map(len, token_ids)))


def _collate(batch, preprocessor):
    texts, labels = zip(*batch)
    token_ids = [preprocessor.transform(t) for t in texts]

    max_width = min(_get_max_width(token_ids), preprocessor.max_length)

    truncated_padded_tokens_ids = []
    for row in token_ids:
        if len(row) > max_width:
            truncated = row[:max_width]
            truncated_padded_tokens_ids.append(truncated)
        else:
            missing = max_width - len(row)
            pad = [PAD_ID] * missing
            truncated_padded_tokens_ids.append(row + pad)

    X = torch.tensor(truncated_padded_tokens_ids, dtype=torch.long)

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
