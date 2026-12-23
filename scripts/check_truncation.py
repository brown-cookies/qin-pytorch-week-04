from src.config import get_config
from src.data.pipeline import load_data
from src.data.split import split_train_val_test
from src.data.tokenizer import word_level_tokenizer


def main(n_examples: int = 5) -> None:
    cfg = get_config()
    split = split_train_val_test(
        data=load_data(cfg.dataset_root), split_path=cfg.split_path)
    limit = cfg.max_length

    n_classes = len(split.class_names)
    totals, cuts = [0] * n_classes, [0] * n_classes
    all_tokens, lost_tokens, examples = 0, 0, []

    for text, label in split.train:
        tokens = word_level_tokenizer(text)
        totals[label] += 1
        all_tokens += len(tokens)

        if len(tokens) > limit:
            cuts[label] += 1
            lost_tokens += len(tokens) - limit
            if len(examples) < n_examples:
                examples.append((label, tokens))

    n_cut, n_total = sum(cuts), sum(totals)
    print(f"max_length: {limit}")
    print(f"articles cut: {n_cut:,} of {n_total:,} ({n_cut / n_total:.2%})")
    print(f"tokens lost: {lost_tokens:,} of {all_tokens:,} "
          f"({lost_tokens / all_tokens:.2%})")

    print("\nby class:")
    for name, cut, total in zip(split.class_names, cuts, totals):
        print(f"  {name:<10} {cut:>4} of {total:,} ({cut / total:.2%})")

    for label, tokens in examples:
        print(f"\n--- {split.class_names[label]}, {len(tokens)} tokens ---")
        print(f"KEPT (last 20): {' '.join(tokens[limit - 20:limit])}")
        print(f"CUT ({len(tokens) - limit}): {' '.join(tokens[limit:])}")


if __name__ == "__main__":
    main()
