import warnings

import numpy as np

from Modele import _sigmoid, run_cli
from ModeleDiscriminatif import ModeleDiscriminatif


class RegressionLogistique(ModeleDiscriminatif):
    """L2-regularized logistic regression fitted with Newton iterations."""

    def __init__(self, max_iter=100, tol=1e-8, l2=1e-3):
        super().__init__()
        if max_iter < 1:
            raise ValueError('max_iter must be at least 1.')
        if tol <= 0:
            raise ValueError('tol must be positive.')
        if l2 < 0:
            raise ValueError('l2 must be non-negative.')
        self.max_iter = max_iter
        self.tol = tol
        self.l2 = l2
        self.n_iter_ = 0
        self.converged_ = False

    def set_name(self):
        return 'RegressionLogistique'

    def fit(self, X, y):
        X, y = self._validate_training_data(X, y)
        design = self._add_intercept(X)
        beta = np.zeros(design.shape[1])
        regularization = np.eye(design.shape[1]) * self.l2
        regularization[0, 0] = 0.0
        self.converged_ = False
        self.n_iter_ = 0

        for iteration in range(1, self.max_iter + 1):
            probabilities = _sigmoid(design @ beta)
            weights = np.maximum(probabilities * (1.0 - probabilities), 1e-12)
            gradient = design.T @ (y - probabilities) - regularization @ beta
            hessian = (
                design.T @ (weights[:, None] * design) + regularization
            )
            try:
                delta_beta = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError as error:
                raise np.linalg.LinAlgError(
                    'Singular logistic Hessian; increase l2 or remove collinear features.',
                ) from error

            beta += delta_beta
            self.n_iter_ = iteration
            if np.max(np.abs(delta_beta)) < self.tol:
                self.converged_ = True
                break

        self.beta = beta
        if not self.converged_:
            warnings.warn(
                f'Logistic regression did not converge after {self.max_iter} iterations.',
                RuntimeWarning,
                stacklevel=2,
            )
        self._set_training_data(X, y)
        return self

    def decision_function(self, X):
        X = self._validate_prediction_data(X)
        return self._add_intercept(X) @ self.beta

    def get_separator(self, X=None):
        X = self._resolve_plot_features(X)
        return self._linear_separator(
            X,
            intercept=self.beta[0],
            coefficients=self.beta[1:],
        )


if __name__ == '__main__':
    run_cli(RegressionLogistique)
