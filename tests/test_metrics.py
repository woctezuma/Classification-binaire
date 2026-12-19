import numpy as np
import pytest

from metrics import (
    average_precision,
    balanced_accuracy,
    binary_pr_curve,
    classification_metrics,
    confusion_matrix,
    per_class_recall,
)


def test_confusion_matrix_and_recalls():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    assert np.array_equal(confusion_matrix(y_true, y_pred), [[1, 1], [0, 2]])
    assert np.allclose(per_class_recall(y_true, y_pred), [0.5, 1.0])
    assert balanced_accuracy(y_true, y_pred) == 0.75


def test_balanced_accuracy_ignores_absent_true_class():
    assert balanced_accuracy([1, 1], [1, 0]) == 0.5
    assert np.isnan(per_class_recall([1, 1], [1, 0])[0])


def test_pr_curve_and_average_precision():
    y_true = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.8, 0.7])
    precision, recall, thresholds = binary_pr_curve(y_true, scores)
    assert np.allclose(precision, [1.0, 1.0, 0.5, 2 / 3, 0.5])
    assert np.allclose(recall, [0.0, 0.5, 0.5, 1.0, 1.0])
    assert np.allclose(thresholds, [0.9, 0.8, 0.7, 0.1])
    assert average_precision(y_true, scores) == pytest.approx(5 / 6)


def test_pr_curve_handles_tied_scores():
    precision, recall, thresholds = binary_pr_curve([0, 1], [0.5, 0.5])
    assert np.allclose(precision, [1.0, 0.5])
    assert np.allclose(recall, [0.0, 1.0])
    assert np.allclose(thresholds, [0.5])
    assert average_precision([0, 1], [0.5, 0.5]) == 0.5


def test_classification_metrics_include_confusion_counts():
    metrics = classification_metrics(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        [0.1, 0.8, 0.7, 0.9],
    )
    assert metrics['error'] == 0.25
    assert metrics['tn'] == 1
    assert metrics['fp'] == 1
    assert metrics['fn'] == 0
    assert metrics['tp'] == 2


def test_pr_curve_requires_a_positive_label():
    with pytest.raises(ValueError, match='positive'):
        binary_pr_curve([0, 0], [0.1, 0.2])


def test_metrics_reject_invalid_inputs():
    with pytest.raises(ValueError, match='equal lengths'):
        confusion_matrix([0, 1], [0])
    with pytest.raises(ValueError, match='binary labels'):
        confusion_matrix([0, 2], [0, 1])
    with pytest.raises(ValueError, match='finite'):
        average_precision([0, 1], [0.1, np.nan])
