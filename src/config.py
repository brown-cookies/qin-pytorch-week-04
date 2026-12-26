from dataclasses import dataclass, replace
from typing import Literal

import torch


@dataclass(frozen=True, slots=True)
class Config:
    """All settings live here; the command line overrides some of them."""
    device: Literal["cpu", "cuda"] = "cpu"
    split_seed: int = 76
    seed: int = 42
    test_size_split: float = 0.15
    val_size_split: float = 0.15
    batch_size: int = 512
    epochs: int = 10
    lr: float = 0.001
    weight_decay: float = 0.01
    num_workers: int = 4
    select_by: Literal["val_loss", "val_acc", "val_f1"] = "val_f1"
    dataset_root: str = "./datasets"
    split_path: str = "./split.json"
    figures_path: str = "figures"

    min_freq: int = 2
    max_length: int = 100


def get_config(*,
               is_smoke: bool = False, lr: float | None = None,
               epochs: int | None = None, batch: int | None = None,
               workers: int | None = None
               ) -> Config:
    """Build the Config for this run."""
    cfg = Config()

    if torch.cuda.is_available():
        cfg = replace(cfg, device="cuda")

    if lr is not None:
        cfg = replace(cfg, lr=lr)
    if epochs is not None:
        cfg = replace(cfg, epochs=epochs)
    if batch is not None:
        cfg = replace(cfg, batch_size=batch)
    if workers is not None:
        cfg = replace(cfg, num_workers=workers)

    if is_smoke:
        cfg = replace(cfg, batch_size=46, epochs=1)

    return cfg
