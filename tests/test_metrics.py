"""Metrics + the trivial baseline."""
import numpy as np

from src.baseline import (
    evaluate_dummy_classifier, fit_dummy_classifier,
)
from src.metrics import compute_metrics


def test_perfect_predictions_score_one():
    y = np.array([0, 1, 2, 2])
    m = compute_metrics(y, y, n_classes=3)
    assert m["accuracy"] == m["f1"] == m["precision"] == m["recall"] == 1.0


def test_confusion_matrix_is_always_n_classes_square():
    # class 3 never appears, but the matrix must still be 4x4
    m = compute_metrics(np.array([0, 1, 2]), np.array([0, 1, 1]), n_classes=4)
    assert np.array(m["confusion"]).shape == (4, 4)


def test_baseline_predicts_most_frequent_class():
    dummy = fit_dummy_classifier(train_labels=[0, 1, 1, 1, 2])
    m = evaluate_dummy_classifier(
        classifier=dummy, labels=[0, 1, 1, 2], n_classes=3)
    assert m["accuracy"] == 0.5   # always "1" -> 2 of 4 correct


def test_baseline_confusion_shape_regression():
    # Old bug: the confusion matrix used the label LIST (with duplicates) as
    # its axes, so 3 classes gave a 6x6 matrix.
    dummy = fit_dummy_classifier(train_labels=[0, 1, 1, 2, 2, 2])
    m = evaluate_dummy_classifier(
        classifier=dummy, labels=[0, 1, 1, 2, 2, 2], n_classes=3)
    assert np.array(m["confusion"]).shape == (3, 3)
