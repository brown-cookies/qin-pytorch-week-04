"""Inspect token and vocabulary statistics for the AG News training split.

Run from the project root:
    python -m scripts.check_vocabulary

The vocabulary statistics are fitted from DataSplit.train only. Validation and
 test are tokenized only to measure out-of-vocabulary (OOV) rates.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Iterable

import numpy as np

from src.data.pipeline import load_data
from src.data.split import split_train_val_test


_TOKEN_PATTERN = re.compile(r"\b\w+(?:'\w+)?\b|[^\w\s]")


def word_level_tokenizer(text: str) -> list[str]:
    """Tokenize text using the project's current word-level rules."""
    if not isinstance(text, str):
        raise TypeError(f"expected text to be str, got {type(text).__name__}")

    return _TOKEN_PATTERN.findall(text.lower().strip())


def tokenize_subset(dataset: Iterable) -> tuple[Counter, list[int], int]:
    """Count tokens and record tokenized article lengths in a dataset subset."""
    token_counts: Counter[str] = Counter()
    sequence_lengths: list[int] = []
    article_count = 0

    for text, _label in dataset:
        tokens = word_level_tokenizer(text)
        token_counts.update(tokens)
        sequence_lengths.append(len(tokens))
        article_count += 1

    return token_counts, sequence_lengths, article_count


def print_corpus_report(
    train_counts: Counter,
    train_lengths: list[int],
    train_articles: int,
    val_articles: int,
    test_articles: int,
    top_k: int,
) -> None:
    """Print basic corpus size, frequency, and sequence-length statistics."""
    total_occurrences = sum(train_counts.values())
    unique_tokens = len(train_counts)

    print("TRAINING CORPUS STATISTICS")
    print(f"Training articles:          {train_articles:,}")
    print(f"Validation articles:        {val_articles:,}")
    print(f"Test articles:              {test_articles:,}")
    print(f"Total token occurrences:    {total_occurrences:,}")
    print(f"Unique token types:         {unique_tokens:,}")
    print(
        f"Singleton token types:      {sum(n == 1 for n in train_counts.values()):,}")
    print(
        f"Types occurring <= 2 times: {sum(n <= 2 for n in train_counts.values()):,}")
    print(
        f"Types occurring <= 5 times: {sum(n <= 5 for n in train_counts.values()):,}")

    print(f"\nTOP {top_k} MOST FREQUENT TOKENS")
    print(f"{'Rank':>4}  {'Token':<24} {'Frequency':>12}")
    print("-" * 44)
    ordered_counts = sorted(
        train_counts.items(), key=lambda item: (-item[1], item[0])
    )
    for rank, (token, frequency) in enumerate(ordered_counts[:top_k], start=1):
        print(f"{rank:>4}  {token[:24]:<24} {frequency:>12,}")

    print("\nTRAINING ARTICLE LENGTHS (TOKENS)")
    if not train_lengths:
        print("No training articles were found.")
        return

    lengths = np.asarray(train_lengths, dtype=np.int64)
    print(f"Minimum:                    {int(lengths.min()):,}")
    print(f"Maximum:                    {int(lengths.max()):,}")
    print(f"Mean:                       {mean(train_lengths):,.2f}")
    print(f"Median:                     {median(train_lengths):,.2f}")
    print(f"P90:                        {np.percentile(lengths, 90):,.2f}")
    print(f"P95:                        {np.percentile(lengths, 95):,.2f}")
    print(f"P99:                        {np.percentile(lengths, 99):,.2f}")


def vocabulary_for_threshold(
    train_counts: Counter,
    min_freq: int,
    max_vocab_size: int | None,
) -> set[str]:
    """Simulate vocabulary filtering and return its ordinary token entries."""
    eligible = [
        (token, frequency)
        for token, frequency in train_counts.items()
        if frequency >= min_freq
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))

    if max_vocab_size is not None:
        ordinary_token_limit = max_vocab_size - 2
        eligible = eligible[:ordinary_token_limit]

    return {token for token, _frequency in eligible}


def oov_statistics(counts: Counter, vocabulary: set[str]) -> tuple[int, int, float]:
    """Return OOV occurrences, OOV token types, and OOV occurrence percentage."""
    total_occurrences = sum(counts.values())
    oov_occurrences = sum(
        frequency for token, frequency in counts.items() if token not in vocabulary
    )
    oov_types = sum(token not in vocabulary for token in counts)
    oov_rate = (oov_occurrences / total_occurrences *
                100) if total_occurrences else 0.0
    return oov_occurrences, oov_types, oov_rate


def print_threshold_report(
    train_counts: Counter,
    val_counts: Counter,
    test_counts: Counter,
    min_freq_values: list[int],
    max_vocab_size: int | None,
) -> None:
    """Compare vocabulary sizes and OOV rates for candidate min_freq values."""
    train_total = sum(train_counts.values())

    print("VOCABULARY THRESHOLD COMPARISON")
    print("Vocabulary size includes PAD and UNK. max_vocab_size, when set, also includes them.")
    header = (
        f"{'min_freq':>8} {'vocab size':>12} {'train coverage':>15} "
        f"{'train OOV':>12} {'val OOV':>12} {'test OOV':>12}"
    )
    print(header)
    print("-" * len(header))

    for min_freq in min_freq_values:
        vocabulary = vocabulary_for_threshold(
            train_counts=train_counts,
            min_freq=min_freq,
            max_vocab_size=max_vocab_size,
        )

        train_oov, _train_oov_types, train_oov_rate = oov_statistics(
            train_counts, vocabulary
        )
        _val_oov, _val_oov_types, val_oov_rate = oov_statistics(
            val_counts, vocabulary
        )
        _test_oov, _test_oov_types, test_oov_rate = oov_statistics(
            test_counts, vocabulary
        )
        train_coverage = 100.0 - train_oov_rate if train_total else 0.0

        print(
            f"{min_freq:>8} {len(vocabulary) + 2:>12,} "
            f"{train_coverage:>14.2f}% {train_oov:>12,} "
            f"{val_oov_rate:>11.2f}% {test_oov_rate:>11.2f}%"
        )

    print("\nOOV RATE DETAILS")
    print("OOV rate = token occurrences not in the training vocabulary / all token occurrences.")
    print("Validation and test are only measured; they are never used to build the vocabulary.")

    for min_freq in min_freq_values:
        vocabulary = vocabulary_for_threshold(
            train_counts=train_counts,
            min_freq=min_freq,
            max_vocab_size=max_vocab_size,
        )
        val_oov, val_types, val_rate = oov_statistics(val_counts, vocabulary)
        test_oov, test_types, test_rate = oov_statistics(
            test_counts, vocabulary)
        print(
            f"min_freq={min_freq}: "
            f"validation OOV={val_rate:.2f}% ({val_oov:,} occurrences, {val_types:,} token types); "
            f"test OOV={test_rate:.2f}% ({test_oov:,} occurrences, {test_types:,} token types)"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure AG News token frequencies and candidate vocabulary sizes."
    )
    parser.add_argument(
        "--dataset-root",
        default="./datasets",
        help="Dataset directory passed to load_data (default: ./datasets).",
    )
    parser.add_argument(
        "--split-path",
        default="./split.json",
        help="Existing train/validation/test split JSON (default: ./split.json).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of most frequent tokens to print (default: 20).",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        nargs="+",
        default=[1, 2, 3, 5],
        help="Minimum frequencies to compare (default: 1 2 3 5).",
    )
    parser.add_argument(
        "--max-vocab-size",
        type=int,
        default=None,
        help="Optional vocabulary cap INCLUDING PAD and UNK (default: no cap).",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not args.min_freq or any(value < 1 for value in args.min_freq):
        parser.error("every --min-freq value must be at least 1")
    if args.max_vocab_size is not None and args.max_vocab_size < 2:
        parser.error("--max-vocab-size must be at least 2 for PAD and UNK")

    args.min_freq = sorted(set(args.min_freq))
    return args


def main() -> None:
    args = parse_args()

    split_path = Path(args.split_path)
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}. Create it first with "
            "`python -m src.main split --out split.json`."
        )

    print("Loading and validating AG News data...")
    data_train, data_test = load_data(args.dataset_root)
    split = split_train_val_test(
        data=(data_train, data_test),
        split_path=split_path,
    )

    print("Tokenizing training subset...")
    train_counts, train_lengths, train_articles = tokenize_subset(split.train)
    print("Tokenizing validation subset for OOV measurement...")
    val_counts, _val_lengths, val_articles = tokenize_subset(split.val)
    print("Tokenizing test subset for OOV measurement...")
    test_counts, _test_lengths, test_articles = tokenize_subset(split.test)

    if train_articles == 0 or sum(train_counts.values()) == 0:
        raise ValueError(
            "The training subset contains no tokenized articles or tokens.")

    print_corpus_report(
        train_counts=train_counts,
        train_lengths=train_lengths,
        train_articles=train_articles,
        val_articles=val_articles,
        test_articles=test_articles,
        top_k=args.top_k,
    )
    print_threshold_report(
        train_counts=train_counts,
        val_counts=val_counts,
        test_counts=test_counts,
        min_freq_values=args.min_freq,
        max_vocab_size=args.max_vocab_size,
    )

    print("\nDone. No vocabulary was saved or fitted to validation/test data.")
    print("The tokenizer in this script mirrors the current implementation. Keep it in sync with your tokenizer module.")


if __name__ == "__main__":
    main()
