import numpy as np

from Modele import run_cli
from ModeleGeneratif import ModeleGeneratif


class LDA(ModeleGeneratif):
    """Linear Discriminant Analysis with optional covariance regularization."""

    def __init__(self, reg_covar=1e-6):
        super().__init__()
        if reg_covar < 0:
            raise ValueError('reg_covar must be non-negative.')
        self.reg_covar = reg_covar
        self.sigma = None
        self.beta_ = None
        self.gamma_ = None

    def set_name(self):
        return 'LDA'

    def fit(self, X, y):
        X, y = self._validate_training_data(X, y)
        class_1 = y == 1.0
        class_0 = ~class_1
        n = len(y)
        n1 = int(np.sum(class_1))

        self.pi = n1 / n
        self.mu1 = X[class_1].mean(axis=0)
        self.mu0 = X[class_0].mean(axis=0)
        centers = np.where(class_1[:, None], self.mu1, self.mu0)
        centered = X - centers
        self.sigma = centered.T @ centered / n
        self.sigma += self.reg_covar * np.eye(X.shape[1])

        try:
            self.beta_ = np.linalg.solve(self.sigma, self.mu1 - self.mu0)
            temporary = np.linalg.solve(self.sigma, self.mu1 + self.mu0)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                'LDA covariance is singular; increase reg_covar.',
            ) from error

        self.gamma_ = float(
            -0.5 * (self.mu1 - self.mu0) @ temporary
            + np.log(self.pi / (1.0 - self.pi))
        )
        self._set_training_data(X, y)
        return self

    def decision_function(self, X):
        X = self._validate_prediction_data(X)
        return self.gamma_ + X @ self.beta_

    def get_separator(self, X=None):
        X = self._resolve_plot_features(X)
        return self._linear_separator(
            X,
            intercept=self.gamma_,
            coefficients=self.beta_,
        )


if __name__ == '__main__':
    run_cli(LDA)
