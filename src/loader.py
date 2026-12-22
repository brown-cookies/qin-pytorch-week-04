import functools as ft

from torch.utils.data import DataLoader


def _collate(batch, preprocessor):
    # TODO: to add collate function per batch (padding should be here)
    return ...


def make_loader(ds, *, batch_size, num_workers, shuffle, preprocessor, pin_memory=False):
    """Create one DataLoader."""
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
        shuffle=shuffle,
        collate_fn=ft.partial(_collate, preprocessor)
    )


def build_loaders(split, cfg, preprocessor):
    """(train_loader, val_loader, test_loader) for a DataSplit."""
    common = dict(
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        pin_memory=cfg.device == "cuda", preprocessor=preprocessor
    )
    return (
        make_loader(split.train, shuffle=True, **common),
        make_loader(split.val, shuffle=False, **common),
        make_loader(split.test, shuffle=False, **common),
    )
