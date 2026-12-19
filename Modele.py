import argparse
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from load_data import (
    get_plot_suffixe,
    get_test_filename,
    get_train_filename,
    read_dataset,
)


def _sigmoid(values):
    values = np.asarray(values, dtype=float)
    probabilities = np.empty_like(values)
    positive = values >= 0
    probabilities[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    probabilities[~positive] = exponential / (1.0 + exponential)
    return probabilities


class Modele(ABC):
    """Base class for binary classifiers with file-based compatibility helpers."""

    def __init__(self):
        self.X = None
        self.Y = None
        self.name = self.set_name()
        self.n_features_in_ = None
        self.is_fitted_ = False

    @abstractmethod
    def set_name(self):
        raise NotImplementedError

    @abstractmethod
    def fit(self, X, y):
        raise NotImplementedError

    @abstractmethod
    def decision_function(self, X):
        raise NotImplementedError

    @abstractmethod
    def get_separator(self, X=None):
        raise NotImplementedError

    def get_name(self):
        return self.name

    def read_data(self, filename, sep='\t'):
        self.X, self.Y = read_dataset(filename, sep=sep)

    def train(self, filename):
        X, y = read_dataset(filename)
        return self.fit(X, y)

    def get_error(self, filename):
        X, y = read_dataset(filename)
        return self.score(X, y)

    def _as_features(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError('X must be a non-empty 2D array.')
        if not np.isfinite(X).all():
            raise ValueError('X must contain only finite values.')
        return X

    def _as_labels(self, y, expected_length=None):
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or y.size == 0:
            raise ValueError('y must be a non-empty 1D array.')
        if expected_length is not None and len(y) != expected_length:
            raise ValueError('X and y must contain the same number of rows.')
        if not np.isfinite(y).all() or not np.isin(y, [0.0, 1.0]).all():
            raise ValueError('y must contain only binary labels 0 or 1.')
        return y

    def _validate_training_data(self, X, y):
        X = self._as_features(X)
        y = self._as_labels(y, expected_length=len(X))
        if np.unique(y).size != 2:
            raise ValueError('Training data must contain both classes 0 and 1.')
        return X, y

    def _set_training_data(self, X, y):
        self.X = X.copy()
        self.Y = y.copy()
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True

    def _validate_prediction_data(self, X):
        if not self.is_fitted_:
            raise RuntimeError('Fit the model before calling this method.')
        X = self._as_features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f'Expected {self.n_features_in_} features, got {X.shape[1]}.',
            )
        return X

    def _resolve_plot_features(self, X=None):
        if not self.is_fitted_:
            raise RuntimeError('Fit the model before calling this method.')
        if X is None:
            if self.X is None:
                raise RuntimeError('No data is available for plotting.')
            X = self.X
        X = self._validate_prediction_data(X)
        if X.shape[1] != 2:
            raise ValueError('Plotting requires exactly two features.')
        return X

    def predict(self, X):
        return (self.decision_function(X) >= 0.0).astype(float)

    def predict_proba(self, X):
        probability_1 = _sigmoid(self.decision_function(X))
        return np.column_stack((1.0 - probability_1, probability_1))

    def score(self, X, y):
        y = self._as_labels(y)
        predictions = self.predict(X)
        if len(y) != len(predictions):
            raise ValueError('X and y must contain the same number of rows.')
        return float(np.mean(predictions != y))

    def _linear_separator(self, X, intercept, coefficients, threshold=0.0):
        X = self._resolve_plot_features(X)
        coefficients = np.asarray(coefficients, dtype=float)
        x_values = np.linspace(X[:, 0].min(), X[:, 0].max(), 200)
        scale = max(1.0, float(np.max(np.abs(coefficients))))
        tolerance = np.finfo(float).eps * scale * 10

        if abs(coefficients[1]) > tolerance:
            y_values = (
                threshold - intercept - coefficients[0] * x_values
            ) / coefficients[1]
            return x_values, y_values

        if abs(coefficients[0]) > tolerance:
            x_value = (threshold - intercept) / coefficients[0]
            y_values = np.linspace(X[:, 1].min(), X[:, 1].max(), 200)
            return np.full_like(y_values, x_value), y_values

        raise ValueError('The model has no linear decision boundary.')

    def display_figure(self, output_name, X=None, Y=None):
        X = self._resolve_plot_features(X)
        if Y is None:
            if self.Y is None:
                raise ValueError('Labels are required for plotting.')
            Y = self.Y
        Y = self._as_labels(Y, expected_length=len(X))

        output_path = Path(output_name)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure = Figure(figsize=(8, 6))
        FigureCanvasAgg(figure)
        try:
            axis = figure.add_subplot(111)
            for label, color, text in [
                (0, 'red', 'Classe 0'),
                (1, 'blue', 'Classe 1'),
            ]:
                mask = Y == label
                if np.any(mask):
                    axis.scatter(
                        X[mask, 0],
                        X[mask, 1],
                        s=12,
                        alpha=0.45,
                        c=color,
                        edgecolors='none',
                        label=text,
                    )

            abscisse, ordonnee = self.get_separator(X)
            if len(abscisse) > 0:
                axis.plot(
                    abscisse,
                    ordonnee,
                    color='black',
                    linewidth=1.5,
                    label='Frontière',
                )
            else:
                axis.text(
                    0.5,
                    0.05,
                    'Aucune frontière dans cette plage',
                    transform=axis.transAxes,
                    ha='center',
                )

            axis.set_title(f'{self.get_name()} — {output_path.stem}')
            axis.set_xlabel('x1')
            axis.set_ylabel('x2')
            axis.grid(alpha=0.2)
            axis.legend()
            figure.tight_layout()
            figure.savefig(output_path, dpi=120)
        finally:
            figure.clear()

    def display_error(self, filename):
        error = self.get_error(filename)
        print(f"Taux d'erreur ({filename}) : {error:.4f} ({error:.2%})")

    def main(self, dataset_letters=('A', 'B', 'C'), output_dir=None):
        output_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path.cwd() / 'artifacts' / 'figures'
        )

        for dataset_letter in dataset_letters:
            train_filename = get_train_filename(dataset_letter)
            test_filename = get_test_filename(dataset_letter)
            self.train(train_filename)
            X_train, y_train = self.X.copy(), self.Y.copy()
            X_test, y_test = read_dataset(test_filename)

            for filename, X, y in [
                (train_filename, X_train, y_train),
                (test_filename, X_test, y_test),
            ]:
                self.display_error(filename)
                output_path = output_dir / (
                    Path(filename).name + get_plot_suffixe(self.get_name())
                )
                self.display_figure(output_path, X=X, Y=y)
        return True


def run_cli(model_class):
    parser = argparse.ArgumentParser(description=f'Classifieur {model_class.__name__}.')
    parser.add_argument(
        '--datasets',
        nargs='+',
        choices=['A', 'B', 'C'],
        default=['A', 'B', 'C'],
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path.cwd() / 'artifacts' / 'figures',
    )
    arguments = parser.parse_args()
    model_class().main(
        dataset_letters=arguments.datasets,
        output_dir=arguments.output_dir,
    )
