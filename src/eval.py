import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_pred, n_classes: int) -> dict:
    """Accuracy, macro precision/recall/F1 and the confusion matrix."""
    labels = list(range(n_classes))

    accuracy = accuracy_score(y_true, y_pred)
    confusion = confusion_matrix(y_true, y_pred, labels=labels)
    f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0)
    precision = precision_score(
        y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(
        y_true, y_pred, average="macro", zero_division=0)

    return {
        "accuracy": float(accuracy),
        "confusion": confusion.tolist(),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }


@torch.no_grad()
def evaluate_model(*, model, loader, n_classes, device):
    """Run the model over `loader` and return the metrics dict."""
    model.eval()

    y_true, y_pred = [], []

    for X, y in loader:
        X = X.to(device)
        y = y.to(device)
        z = model(X)

        probs = ...

        y_pred.append(probs.cpu().numpy())
        y_true.append(y.cpu().numpy())

    return compute_metrics(
        np.concatenate(y_true), np.concatenate(y_pred), n_classes,
    )
