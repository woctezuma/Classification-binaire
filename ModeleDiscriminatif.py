import numpy as np

from Modele import Modele


class ModeleDiscriminatif(Modele):
    """Base class for discriminative binary classifiers."""

    def __init__(self):
        super().__init__()
        self.beta = None

    def _add_intercept(self, X):
        return np.column_stack((np.ones(X.shape[0]), X))
