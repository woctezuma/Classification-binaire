import numpy as np
import pytest

from LDA import LDA
from QDA import QDA
from RegressionLineaire import RegressionLineaire
from RegressionLogistique import RegressionLogistique
from load_data import (
    DATA_DIR,
    get_test_filename,
    get_train_filename,
    read_dataset,
)


def test_fit_predict_score_and_compatibility(
    model_class,
    dataset_letter,
    training_data,
    test_data,
):
    X_train, y_train = training_data
    X_test, y_test = test_data
    model = model_class().fit(X_train, y_train)

    assert model.is_fitted_
    assert model.n_features_in_ == 2
    predictions = model.predict(X_test)
    assert predictions.shape == y_test.shape
    assert set(np.unique(predictions)) <= {0.0, 1.0}
    assert model.score(X_test, y_test) < 0.1

    X_before = model.X.copy()
    y_before = model.Y.copy()
    compatibility_error = model.get_error(get_test_filename(dataset_letter))
    assert compatibility_error == model.score(X_test, y_test)
    assert np.array_equal(model.X, X_before)
    assert np.array_equal(model.Y, y_before)

    probabilities = model.predict_proba(X_test)
    assert probabilities.shape == (len(X_test), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.array_equal(predictions, (probabilities[:, 1] >= 0.5).astype(float))


def test_logistic_regression_converges(training_data):
    model = RegressionLogistique().fit(*training_data)
    assert model.converged_
    assert 0 < model.n_iter_ <= model.max_iter
    assert np.isfinite(model.beta).all()


def test_logistic_regression_warns_when_iteration_limit_is_reached(training_data):
    model = RegressionLogistique(max_iter=1, tol=1e-30)
    with pytest.warns(RuntimeWarning, match='did not converge'):
        model.fit(*training_data)
    assert not model.converged_
    assert model.n_iter_ == 1


@pytest.mark.parametrize('model_class', [RegressionLogistique, LDA, QDA])
def test_extreme_probabilities_are_finite(model_class):
    model = model_class().fit(*read_dataset(get_train_filename('A')))
    probabilities = model.predict_proba(
        np.array([[1e6, 1e6], [-1e6, -1e6], [0.0, 0.0]])
    )
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_prediction_and_plotting_require_fit(model_class):
    model = model_class()
    with pytest.raises(RuntimeError, match='Fit the model'):
        model.predict([[0.0, 0.0]])
    with pytest.raises(RuntimeError, match='Fit the model'):
        model.get_separator()


@pytest.mark.parametrize(
    ('X', 'y', 'message'),
    [
        ([[0.0, 0.0], [1.0, 1.0]], [0.0, 0.0], 'both classes'),
        ([[0.0, 0.0], [1.0, 1.0]], [0.0, 2.0], 'binary labels'),
        ([[0.0, 0.0], [1.0, 1.0]], [0.0], 'same number'),
        ([[0.0, np.nan], [1.0, 1.0]], [0.0, 1.0], 'finite'),
    ],
)
def test_invalid_training_data_is_rejected(model_class, X, y, message):
    with pytest.raises(ValueError, match=message):
        model_class().fit(X, y)


def test_prediction_feature_count_is_validated(training_data):
    model = LDA().fit(*training_data)
    with pytest.raises(ValueError, match='Expected 2 features'):
        model.predict([[0.0, 1.0, 2.0]])


def test_linear_regression_matches_direct_least_squares(training_data):
    X, y = training_data
    model = RegressionLineaire().fit(X, y)
    design = np.column_stack((np.ones(len(X)), X))
    expected = np.linalg.lstsq(design, y, rcond=None)[0]
    assert np.allclose(model.beta, expected)


def test_qda_matches_gaussian_log_likelihood_ratio():
    X = np.array([
        [0.0, 0.0],
        [0.0, 2.0],
        [2.0, 0.0],
        [2.0, 2.0],
        [4.0, 4.0],
        [4.0, 6.0],
        [6.0, 4.0],
        [6.0, 8.0],
    ])
    y = np.array([0.0] * 4 + [1.0] * 4)
    model = QDA(reg_covar=0.0).fit(X, y)
    points = np.array([[1.0, 1.5], [4.0, 5.0], [8.0, -2.0]])

    expected = []
    for point in points:
        distances = []
        log_determinants = []
        for label in [1, 0]:
            class_X = X[y == label]
            mean = class_X.mean(axis=0)
            centered = class_X - mean
            covariance = centered.T @ centered / len(class_X)
            difference = point - mean
            distances.append(difference @ np.linalg.solve(covariance, difference))
            log_determinants.append(np.linalg.slogdet(covariance)[1])
        expected.append(
            0.5 * (log_determinants[1] - log_determinants[0])
            - 0.5 * distances[0]
            + 0.5 * distances[1]
        )

    assert np.allclose(model.decision_function(points), expected)


@pytest.mark.parametrize('model_class', [LDA, QDA])
def test_singular_covariance_has_descriptive_error(model_class):
    X = np.array([[float(value), float(value)] for value in range(6)])
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match='singular'):
        model_class(reg_covar=0.0).fit(X, y)


def test_separator_is_nonempty(
    model_class,
    dataset_letter,
    training_data,
    test_data,
):
    model = model_class().fit(*training_data)
    abscisse, ordonnee = model.get_separator(test_data[0])
    assert np.sum(np.isfinite(abscisse)) > 1
    assert np.sum(np.isfinite(ordonnee)) > 1


def test_main_writes_only_to_requested_output_directory(model_class, tmp_path, capsys):
    data_files_before = set(DATA_DIR.iterdir())
    assert model_class().main(dataset_letters=['C'], output_dir=tmp_path)
    assert len(list(tmp_path.glob('*.png'))) == 2
    assert set(DATA_DIR.iterdir()) == data_files_before
    assert "Taux d'erreur" in capsys.readouterr().out
