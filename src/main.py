import sys

from src import commands
from src.cli import parse_args


def main(argv=None) -> int:
    args = parse_args(argv)

    handlers = {
        "run": lambda: commands.command_run(
            seeds=args.seed, lr=args.lr, epochs=args.epochs,
            batch=args.batch, workers=args.workers,
        ),
        "split": lambda: commands.command_split(args.out),
        "train": lambda: commands.command_train(
            args.out, model_name=args.model, is_smoke=args.smoke,
            lr=args.lr, epochs=args.epochs,
            batch=args.batch, workers=args.workers,
        ),
        "evaluate": lambda: commands.command_evaluate(
            args.checkpoint, args.metrics_out, split_set=args.set,
        ),
    }

    handlers[args.command]()

    return 0


if __name__ == "__main__":
    sys.exit(main())
