import pytest

from LDA import LDA
from QDA import QDA
from RegressionLineaire import RegressionLineaire
from RegressionLogistique import RegressionLogistique
from load_data import get_test_filename, get_train_filename, read_dataset

MODEL_CLASSES = [
    RegressionLineaire,
    RegressionLogistique,
    LDA,
    QDA,
]


@pytest.fixture(params=MODEL_CLASSES, ids=lambda model: model.__name__)
def model_class(request):
    return request.param


@pytest.fixture(params=['A', 'B', 'C'])
def dataset_letter(request):
    return request.param


@pytest.fixture
def training_data(dataset_letter):
    return read_dataset(get_train_filename(dataset_letter))


@pytest.fixture
def test_data(dataset_letter):
    return read_dataset(get_test_filename(dataset_letter))
