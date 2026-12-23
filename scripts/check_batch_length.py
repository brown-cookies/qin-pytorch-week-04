import numpy as np
from torch.utils.data import DataLoader

from src.config import get_config
from src.data.pipeline import load_data
from src.data.split import split_train_val_test
from src.data.tokenizer import word_level_tokenizer
from src.train import seed_everything


def show_samples(loader, max_length, n_samples=10):
    """Print raw texts, then their tokens padded to the batch width."""
    texts, _labels = next(iter(loader))
    batch = [word_level_tokenizer(t)[:max_length] for t in texts]
    width = max(map(len, batch))  # longest in the whole batch

    for i, (text, tokens) in enumerate(zip(texts[:n_samples], batch), start=1):
        n_pad = width - len(tokens)
        print(
            f"\n--- sample {i}: {len(tokens)} tokens + {n_pad} pads = {width} ---")
        print(f"BEFORE:\n{text}")
        print(f"AFTER:\n{tokens + ['<pad>'] * n_pad}")


def main():
    cfg = get_config()
    seed_everything(cfg.seed)
    split = split_train_val_test(
        data=load_data(cfg.dataset_root), split_path=cfg.split_path)
    loader = DataLoader(split.train, batch_size=cfg.batch_size, shuffle=True)

    widths, real, padded = [], 0, 0
    for texts, _labels in loader:
        lengths = [min(len(word_level_tokenizer(t)), cfg.max_length)
                   for t in texts]
        widths.append(max(lengths))
        real += sum(lengths)
        padded += max(lengths) * len(lengths)

    widths = np.array(widths)
    print(f"batches: {len(widths)} (batch size {cfg.batch_size})")
    print(f"longest per batch: min {widths.min()}, "
          f"median {np.median(widths):.0f}, max {widths.max()}")
    print(f"batches at max_length={cfg.max_length}: "
          f"{(widths == cfg.max_length).mean():.1%}")
    print(f"padding share: {1 - real / padded:.1%}")
    show_samples(loader, cfg.max_length)


if __name__ == "__main__":
    main()
