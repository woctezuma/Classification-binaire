import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from Modele import run_cli
from ModeleGeneratif import ModeleGeneratif


class QDA(ModeleGeneratif):
    """Quadratic Discriminant Analysis using covariance eigendecompositions."""

    def __init__(self, reg_covar=1e-6, grid_size=200):
        super().__init__()
        if reg_covar < 0:
            raise ValueError('reg_covar must be non-negative.')
        if grid_size < 2:
            raise ValueError('grid_size must be at least 2.')
        self.reg_covar = reg_covar
        self.grid_size = grid_size
        self.sigma1 = None
        self.sigma0 = None

    def set_name(self):
        return 'QDA'

    def _decompose_covariance(self, covariance, class_name):
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if np.any(eigenvalues <= 0):
            raise ValueError(
                f'QDA covariance for class {class_name} is singular; '
                'increase reg_covar.',
            )
        return eigenvalues, eigenvectors

    def fit(self, X, y):
        X, y = self._validate_training_data(X, y)
        class_1 = y == 1.0
        class_0 = ~class_1
        X1, X0 = X[class_1], X[class_0]
        n1, n0 = len(X1), len(X0)

        self.pi = n1 / len(y)
        self.mu1 = X1.mean(axis=0)
        self.mu0 = X0.mean(axis=0)
        centered_1 = X1 - self.mu1
        centered_0 = X0 - self.mu0
        regularization = self.reg_covar * np.eye(X.shape[1])
        self.sigma1 = centered_1.T @ centered_1 / n1 + regularization
        self.sigma0 = centered_0.T @ centered_0 / n0 + regularization

        self.eigenvalues1_, self.eigenvectors1_ = self._decompose_covariance(
            self.sigma1,
            1,
        )
        self.eigenvalues0_, self.eigenvectors0_ = self._decompose_covariance(
            self.sigma0,
            0,
        )
        self.log_det1_ = float(np.log(self.eigenvalues1_).sum())
        self.log_det0_ = float(np.log(self.eigenvalues0_).sum())
        self.log_prior_ = float(np.log(self.pi / (1.0 - self.pi)))
        self._set_training_data(X, y)
        return self

    @staticmethod
    def _mahalanobis(X, mean, eigenvalues, eigenvectors):
        projected = (X - mean) @ eigenvectors
        return np.sum(projected * projected / eigenvalues, axis=1)

    def decision_function(self, X):
        X = self._validate_prediction_data(X)
        distance_1 = self._mahalanobis(
            X,
            self.mu1,
            self.eigenvalues1_,
            self.eigenvectors1_,
        )
        distance_0 = self._mahalanobis(
            X,
            self.mu0,
            self.eigenvalues0_,
            self.eigenvectors0_,
        )
        return (
            self.log_prior_
            + 0.5 * (self.log_det0_ - self.log_det1_)
            - 0.5 * distance_1
            + 0.5 * distance_0
        )

    def get_separator(self, X=None):
        X = self._resolve_plot_features(X)
        x_padding = max(float(np.ptp(X[:, 0])) * 0.05, 1e-6)
        y_padding = max(float(np.ptp(X[:, 1])) * 0.05, 1e-6)
        x_values = np.linspace(
            X[:, 0].min() - x_padding,
            X[:, 0].max() + x_padding,
            self.grid_size,
        )
        y_values = np.linspace(
            X[:, 1].min() - y_padding,
            X[:, 1].max() + y_padding,
            self.grid_size,
        )
        grid_x, grid_y = np.meshgrid(x_values, y_values)
        grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        scores = self.decision_function(grid).reshape(grid_x.shape)

        figure = Figure()
        FigureCanvasAgg(figure)
        try:
            axis = figure.add_subplot(111)
            contour = axis.contour(
                grid_x,
                grid_y,
                scores,
                levels=[0.0],
            )
            segments = [
                segment for segment in contour.allsegs[0] if len(segment) > 1
            ]
        finally:
            figure.clear()

        if not segments:
            return np.array([]), np.array([])

        x_parts = []
        y_parts = []
        for index, segment in enumerate(segments):
            if index:
                x_parts.append(np.array([np.nan]))
                y_parts.append(np.array([np.nan]))
            x_parts.append(segment[:, 0])
            y_parts.append(segment[:, 1])
        return np.concatenate(x_parts), np.concatenate(y_parts)


if __name__ == '__main__':
    run_cli(QDA)
