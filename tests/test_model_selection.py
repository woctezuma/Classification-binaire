import numpy as np
import pytest

from LDA import LDA
from model_selection import cross_validate, stratified_kfold


def test_stratified_folds_are_disjoint_covering_and_reproducible():
    y = np.array([0] * 10 + [1] * 5)
    folds = stratified_kfold(y, n_splits=5, random_state=7)
    repeated = stratified_kfold(y, n_splits=5, random_state=7)
    all_validation = []

    for (training, validation), (repeated_training, repeated_validation) in zip(
        folds,
        repeated,
    ):
        assert not set(training) & set(validation)
        assert set(training) | set(validation) == set(range(len(y)))
        assert np.sum(y[validation] == 0) == 2
        assert np.sum(y[validation] == 1) == 1
        assert np.array_equal(training, repeated_training)
        assert np.array_equal(validation, repeated_validation)
        all_validation.extend(validation.tolist())

    assert sorted(all_validation) == list(range(len(y)))


def test_stratified_folds_reject_impossible_split():
    with pytest.raises(ValueError, match='smallest class count'):
        stratified_kfold([0, 0, 0, 1], n_splits=2)
    with pytest.raises(ValueError, match='at least 2'):
        stratified_kfold([0, 1], n_splits=1)


def test_cross_validate_is_deterministic(training_data):
    X, y = training_data
    first = cross_validate(LDA, X, y, n_splits=3, random_state=11)
    second = cross_validate(LDA, X, y, n_splits=3, random_state=11)
    assert first == second
    assert len(first['errors']) == 3
    assert len(first['balanced_accuracies']) == 3
    assert 0.0 <= first['error_mean'] <= 1.0
    assert first['error_std'] >= 0.0
