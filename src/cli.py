
import argparse

from src.model import MyModel, MODELS


def _positive_int(value: str) -> int:
    """argparse type: an integer >= 1."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")

    return parsed


def _positive_float(value: str) -> float:
    """argparse type: a number > 0."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc

    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")

    return parsed


def _seed_list(value: str) -> list[int]:
    """argparse type: comma-separated seeds, e.g. '14,15,16'."""
    try:
        seeds = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be comma-separated integers, e.g. 14,15,16"
        ) from exc

    if any(seed < 0 for seed in seeds):
        raise argparse.ArgumentTypeError("seeds must be 0 or greater")

    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("seeds must not repeat")

    return seeds


def _add_training_options(p: argparse.ArgumentParser) -> None:
    """Options shared by `run` and `train` (so they are written once)."""
    p.add_argument("--lr", type=_positive_float, default=None,
                   help="learning rate (default: from .env)")
    p.add_argument("--epochs", type=_positive_int, default=None,
                   help="number of epochs (default: from .env)")
    p.add_argument("--batch", type=_positive_int, default=None,
                   help="batch size (default: from .env)")
    p.add_argument("--workers", type=_positive_int, default=None,
                   help="number of data loader workers (default: from .env)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.main")

    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="full demo: train, evaluate, plot")
    p.add_argument(
        "--seed", type=_seed_list, default=[1], metavar="SEEDS",
        help="comma-separated run seeds, e.g. 1,2,3 (default: 1)"
    )

    _add_training_options(p)

    p = sub.add_parser("split", help="write the train/validation/test split")
    p.add_argument("--out", required=True)

    p = sub.add_parser("train", help="train one model and save a checkpoint")
    p.add_argument(
        "--smoke", action="store_true",
        help="tiny, fast run for CI"
    )
    p.add_argument("--out", required=True)
    _add_training_options(p)

    p = sub.add_parser(
        "evaluate", help="evaluate a checkpoint on val or test set"
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--metrics-out", required=True)
    p.add_argument(
        "--set", choices=["val", "test"], default="val",
        help="which split to evaluate on (default: val)"
    )

    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)
