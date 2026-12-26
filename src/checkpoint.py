from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class CheckpointMeta:
    """Everything `evaluate` needs besides the weights."""
    model_name: str
    class_names: list[str]
    preprocessor: dict[str, Any]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def save_checkpoint(*, path, name, epoch, model, optimizer, history, best_score, select_by, meta: CheckpointMeta) -> Path:
    """Write one checkpoint file to `path/name`."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "history": history,
        "best_score": best_score,
        "select_by": select_by,
        "rng_state": torch.get_rng_state(),
        "meta": asdict(meta),
    }
    target = directory / name
    torch.save(state, target)
    return target


def read_checkpoint(path) -> dict:
    """Read a checkpoint file (tensors and plain data only, nothing executable)."""
    return torch.load(path, map_location="cpu", weights_only=True)


def load_checkpoint(*, path, model, optimizer=None) -> dict:
    """Load weights into `model` (and `optimizer`, if given)."""
    ckpt = read_checkpoint(path)

    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    return ckpt


def meta_from_checkpoint(ckpt: dict) -> CheckpointMeta:
    return CheckpointMeta(**ckpt["meta"])
