import numpy as np


def _validate_inputs(y_true, values, value_name):
    y_true = np.asarray(y_true, dtype=float)
    values = np.asarray(values, dtype=float)
    if y_true.ndim != 1 or values.ndim != 1:
        raise ValueError('Metric inputs must be 1D arrays.')
    if y_true.size == 0 or len(y_true) != len(values):
        raise ValueError('Metric inputs must be non-empty and have equal lengths.')
    if not np.isin(y_true, [0.0, 1.0]).all():
        raise ValueError('y_true must contain only binary labels 0 or 1.')
    if not np.isfinite(values).all():
        raise ValueError(f'{value_name} must contain only finite values.')
    return y_true, values


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred, 'y_pred')
    if not np.isin(y_pred, [0.0, 1.0]).all():
        raise ValueError('y_pred must contain only binary labels 0 or 1.')
    matrix = np.zeros((2, 2), dtype=int)
    for actual, predicted in zip(y_true.astype(int), y_pred.astype(int)):
        matrix[actual, predicted] += 1
    return matrix


def per_class_recall(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred)
    recalls = np.full(2, np.nan)
    for label in [0, 1]:
        total = matrix[label, :].sum()
        if total:
            recalls[label] = matrix[label, label] / total
    return recalls


def balanced_accuracy(y_true, y_pred):
    return float(np.nanmean(per_class_recall(y_true, y_pred)))


def binary_pr_curve(y_true, scores):
    y_true, scores = _validate_inputs(y_true, scores, 'scores')
    positive_count = int(y_true.sum())
    if positive_count == 0:
        raise ValueError('PR curves require at least one positive label.')

    order = np.argsort(-scores, kind='mergesort')
    sorted_labels = y_true[order]
    sorted_scores = scores[order]
    distinct = np.where(np.diff(sorted_scores))[0]
    threshold_indices = np.r_[distinct, len(sorted_scores) - 1]
    true_positives = np.cumsum(sorted_labels)[threshold_indices]
    false_positives = threshold_indices + 1 - true_positives
    group_precision = true_positives / (true_positives + false_positives)
    group_recall = true_positives / positive_count

    precision = np.r_[1.0, group_precision]
    recall = np.r_[0.0, group_recall]
    thresholds = sorted_scores[threshold_indices]
    return precision, recall, thresholds


def average_precision(y_true, scores):
    precision, recall, _ = binary_pr_curve(y_true, scores)
    return float(np.sum(np.diff(recall) * precision[1:]))


def classification_metrics(y_true, y_pred, scores):
    matrix = confusion_matrix(y_true, y_pred)
    recalls = per_class_recall(y_true, y_pred)
    return {
        'error': float(np.mean(np.asarray(y_pred) != np.asarray(y_true))),
        'balanced_accuracy': balanced_accuracy(y_true, y_pred),
        'recall_0': float(recalls[0]),
        'recall_1': float(recalls[1]),
        'pr_auc': average_precision(y_true, scores),
        'tn': int(matrix[0, 0]),
        'fp': int(matrix[0, 1]),
        'fn': int(matrix[1, 0]),
        'tp': int(matrix[1, 1]),
    }
