import sys

from src import command
from src.cli import parse_args


def main(argv=None) -> int:
    args = parse_args(argv)

    handlers = {
        "run": lambda: command.command_run(
            seeds=args.seed, model_name=args.model, lr=args.lr,
            epochs=args.epochs, batch=args.batch, workers=args.workers,
            resume_from=args.resume_from
        ),
        "train": lambda: command.command_train(
            args.out, model_name=args.model, is_smoke=args.smoke,
            lr=args.lr, epochs=args.epochs,
            batch=args.batch, workers=args.workers,
            resume_from=args.resume_from
        ),
        "split": lambda: command.command_split(args.out),
        "evaluate": lambda: command.command_evaluate(
            args.checkpoint, args.metrics_out, split_set=args.set,
            workers=args.workers,
        ),
    }

    handlers[args.command]()

    return 0


if __name__ == "__main__":
    sys.exit(main())
