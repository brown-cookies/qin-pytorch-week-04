from collections.abc import Callable

from torch import nn

from src.data.preprocessor import Preprocessor

MODELS: dict[str, Callable[..., nn.Module]] = {}

DEFAULT_MODEL = "transformer"


def register_model(name: str):
    def decorator(cls):
        if name in MODELS:
            raise ValueError(f"model {name!r} is already registered")
        MODELS[name] = cls
        return cls

    return decorator


def build_model(name: str, n_classes: int, preprocessor: Preprocessor) -> nn.Module:
    if name not in MODELS:
        registered = ", ".join(sorted(MODELS)) or "none yet"
        raise ValueError(f"Unknown model {name!r}. Registered: {registered}")

    return MODELS[name](n_classes=n_classes, preprocessor=preprocessor)
