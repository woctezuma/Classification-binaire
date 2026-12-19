from Modele import Modele


class ModeleGeneratif(Modele):
    """Base class for generative binary classifiers."""

    def __init__(self):
        super().__init__()
        self.pi = None
        self.mu1 = None
        self.mu0 = None
