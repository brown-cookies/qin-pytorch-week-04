import statistics
import time
from pathlib import Path

import torch

from src import command
from src.checkpoint import meta_from_checkpoint, read_checkpoint
from src.config import get_config
from src.data.pipeline import load_data
from src.data.preprocessor import Preprocessor
from src.data.split import split_train_val_test
from src.loader import _collate
from src.model import build_model

MODELS = ("linear", "bag", "transformer")
N_TEXTS = 200
REPEATS = 10


def load(name):
    ckpt = read_checkpoint(Path("runs") / name / "seed-1" / "best_run.pt")
    meta = meta_from_checkpoint(ckpt)
    preprocessor = Preprocessor.from_dict(meta.preprocessor)
    model = build_model(meta.model_name, meta.n_classes, preprocessor)
    model.load_state_dict(ckpt["model"])
    return model.eval(), preprocessor


@torch.inference_mode()
def run_once(model, preprocessor, texts):
    start = time.perf_counter()
    for text in texts:
        X, _ = _collate([(text, 0)], preprocessor)
        model(X).argmax(dim=1)
    return (time.perf_counter() - start) * 1000 / len(texts)


def main():
    cfg = get_config()
    split = split_train_val_test(
        data=load_data(cfg.dataset_root), split_path=cfg.split_path)
    texts = [split.val[i][0] for i in range(N_TEXTS)]

    print(f"CPU only, {torch.get_num_threads()} threads")
    print("| Model | CPU inference / text |\n|---|---:|")

    for name in MODELS:
        model, preprocessor = load(name)
        run_once(model, preprocessor, texts)  # warm-up, not counted
        times = [run_once(model, preprocessor, texts) for _ in range(REPEATS)]
        print(f"| {name} | {statistics.mean(times):.3f} "
              f"± {statistics.stdev(times):.3f} ms |")


if __name__ == "__main__":
    main()
