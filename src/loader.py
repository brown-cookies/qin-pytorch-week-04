from torch.utils.data import DataLoader


def make_loader(ds, *, batch_size, num_workers, shuffle, pin_memory=False):
    """Create one DataLoader."""
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
        shuffle=shuffle,
    )


def build_loaders(split, cfg):
    """(train_loader, val_loader, test_loader) for a DataSplit."""
    common = dict(
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        pin_memory=cfg.device == "cuda"
    )
    return (
        make_loader(split.train, shuffle=True, **common),
        make_loader(split.val, shuffle=False, **common),
        make_loader(split.test, shuffle=False, **common),
    )
