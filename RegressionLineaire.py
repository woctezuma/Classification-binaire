import numpy as np

from Modele import run_cli
from ModeleDiscriminatif import ModeleDiscriminatif


class RegressionLineaire(ModeleDiscriminatif):
    """Linear regression with a 0.5 classification threshold."""

    def set_name(self):
        return 'RegressionLineaire'

    def fit(self, X, y):
        X, y = self._validate_training_data(X, y)
        design = self._add_intercept(X)
        self.beta = np.linalg.lstsq(design, y, rcond=None)[0]
        self._set_training_data(X, y)
        return self

    def decision_function(self, X):
        X = self._validate_prediction_data(X)
        return self._add_intercept(X) @ self.beta - 0.5

    def predict_proba(self, X):
        probability_1 = np.clip(self.decision_function(X) + 0.5, 0.0, 1.0)
        return np.column_stack((1.0 - probability_1, probability_1))

    def get_separator(self, X=None):
        X = self._resolve_plot_features(X)
        return self._linear_separator(
            X,
            intercept=self.beta[0],
            coefficients=self.beta[1:],
            threshold=0.5,
        )


if __name__ == '__main__':
    run_cli(RegressionLineaire)
