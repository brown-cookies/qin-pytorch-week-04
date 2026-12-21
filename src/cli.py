import argparse

from src.model import DEFAULT_MODEL


def _positive_int(value: str) -> int:
    """argparse type: an integer >= 1."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")

    return parsed


def _non_negative_int(value: str) -> int:
    """argparse type: an integer >= 0 (0 workers = load data in the main process)."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if parsed < 0:
        raise argparse.ArgumentTypeError("must be 0 or greater")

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


def _add_workers(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workers", type=_non_negative_int, default=None,
                   help="data loader workers, 0 = none (default: from Config)")


def _add_resume_option(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--resume", type=str, default=None, metavar="CHECKPOINT",
        help="path to a checkpoint to resume training from (default: none)")


def _add_training_options(p: argparse.ArgumentParser) -> None:
    """Options shared by `run` and `train` (so they are written once)."""
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="registered model name (default: %(default)s)")
    p.add_argument("--lr", type=_positive_float, default=None,
                   help="learning rate (default: from Config)")
    p.add_argument("--epochs", type=_positive_int, default=None,
                   help="number of epochs (default: from Config)")
    p.add_argument("--batch", type=_positive_int, default=None,
                   help="batch size (default: from Config)")
    _add_workers(p)
    _add_resume_option(p)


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
    _add_workers(p)

    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)
