from pathlib import Path

import matplotlib.pyplot as plt

from src.config import get_config
from src.data.pipeline import load_data
from src.data.split import split_train_val_test
from src.data.tokenizer import word_level_tokenizer


def main():
    cfg = get_config()
    split = split_train_val_test(
        data=load_data(cfg.dataset_root), split_path=cfg.split_path
    )

    # Train only: this is what max_length is chosen from
    lengths = [len(word_level_tokenizer(text)) for text, _ in split.train]

    plt.figure(figsize=(8, 4))
    plt.hist(lengths, bins=range(0, max(lengths) + 6, 5))
    plt.axvline(
        cfg.max_length, color="red", linestyle="--",
        label=f"max_length = {cfg.max_length}",
    )
    plt.xlabel("Tokens per text")
    plt.ylabel("Number of training texts")
    plt.title("Training text lengths")
    plt.legend()
    plt.tight_layout()

    out = Path(cfg.figures_path) / "length_distribution.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
