import json
from pathlib import Path

from matplotlib import pyplot as plt


def export_json(path, obj) -> None:
    """Write `obj` to a JSON file (creating the folder if needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=4), encoding="utf-8")


def plot_history(history, fig_path, show) -> None:
    """Plot training loss, validation loss and validation accuracy per epoch."""
    train_loss = history["train_loss_per_epoch"]
    val_loss = history["val_loss_per_epoch"]
    val_acc = history["val_acc_per_epoch"]

    epochs = range(1, len(train_loss) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

    # Left: loss curves. Train going down while val goes up = overfitting.
    ax_loss.plot(epochs, train_loss, label="train loss", marker="o", ms=3)
    ax_loss.plot(epochs, val_loss, label="val loss", marker="o", ms=3)
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    # Right: validation accuracy.
    ax_acc.plot(epochs, val_acc, label="val accuracy", color="tab:green",
                marker="o", ms=3)
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("Validation accuracy")
    ax_acc.set_ylim(0, 1)
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, Path(fig_path) / "history.png", dpi=120, show=show)


def plot_confusion(confusion, class_names, fig_path, show) -> None:
    """Plot the confusion matrix (rows = true class, columns = predicted)."""
    fig, ax = plt.subplots(figsize=(20, 18))

    image = ax.imshow(confusion, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)

    fig.tight_layout()
    _save_figure(fig, Path(fig_path) /
                 "confusion_matrix.png", dpi=150, show=show)


def _save_figure(fig, save_path: Path, *, dpi: int, show: bool) -> None:
    """Save a figure, optionally show it, then free its memory."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"Saved figure to {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def print_numbers(metrics) -> None:
    """Print the metrics in a small readable box."""
    print("\n" + "=" * 35)
    print("         MODEL EVALUATION")
    print("=" * 35)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    print("=" * 35)
