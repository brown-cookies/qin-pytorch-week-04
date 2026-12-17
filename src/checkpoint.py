
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class CheckpointMeta:
    model_name: str
    class_names: list[str]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def save_checkpoint(*, path, name, epoch, model, optimizer, history,
                    best_val_loss, meta: CheckpointMeta):
    """Write one checkpoint file to `path/name`."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "history": history,
        "best_val_loss": best_val_loss,
        "rng_state": torch.get_rng_state(),
        "meta": asdict(meta),
    }
    torch.save(state, directory / name)


def load_checkpoint(*, path, name, model, optimizer) -> dict:
    """Load weights into `model` and `optimizer`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    return ckpt


def meta_from_checkpoint(ckpt: dict, *, path, class_names=None) -> CheckpointMeta:
    if "meta" in ckpt:
        return CheckpointMeta(**ckpt["meta"])

    if class_names is None:
        raise LegacyCheckpointError(
            f"{path} is an old-format checkpoint without class names. "
            "Pass class_names= (e.g. from the dataset) to load it."
        )

    return CheckpointMeta(
        model_name=Path(path).parent.parent.name,
        class_names=list(class_names),
        image_size=int(ckpt["image_size"]),
        image_mean=list(ckpt["image_mean"]),
        image_std=list(ckpt["image_std"]),
    )
