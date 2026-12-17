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
