from pathlib import Path

from src import command
from src.checkpoint import meta_from_checkpoint, read_checkpoint
from src.data.preprocessor import Preprocessor
from src.model import build_model

MODELS = ("linear", "bag", "transformer")


def main():
    print("| Model | Trainable params | Total params | Checkpoint size |")
    print("|---|---:|---:|---:|")

    for name in MODELS:
        path = Path("runs") / name / "seed-1" / "best_run.pt"
        meta = meta_from_checkpoint(read_checkpoint(path))
        preprocessor = Preprocessor.from_dict(meta.preprocessor)
        model = build_model(meta.model_name, meta.n_classes, preprocessor)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        size = path.stat().st_size / 1e6

        print(f"| {name} | {trainable:,} | {total:,} | ~{size:.1f} MB |")


if __name__ == "__main__":
    main()
