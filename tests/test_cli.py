"""Command-line parsing."""
import pytest

from src.cli import parse_args


def test_no_command_is_an_error():
    with pytest.raises(SystemExit):
        parse_args([])


def test_run_flags_and_overrides():
    args = parse_args(["run", "--custom", "--feature", "--seed", "3",
                       "--lr", "0.001", "--epochs", "5"])
    assert args.custom and args.feature and not args.fine_tune
    assert (args.seed, args.lr, args.epochs) == (3, 0.001, 5)


def test_train_defaults_to_custom_cnn():
    args = parse_args(["train", "--out", "runs/x"])
    assert args.model == "custom-cnn" and args.lr is None


@pytest.mark.parametrize("bad", [["run", "--seed", "0"],
                                 ["run", "--lr", "-1"],
                                 ["train", "--out", "x", "--model", "nope"]])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(SystemExit):
        parse_args(bad)


def test_predict_options():
    args = parse_args(["predict", "--checkpoint", "c.pt", "--image", "i.jpg"])
    assert args.top_k == 3
