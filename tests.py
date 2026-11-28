import unittest

import load_data
from load_data import get_test_filename, get_train_filename
from LDA import LDA
from QDA import QDA
from RegressionLineaire import RegressionLineaire
from RegressionLogistique import RegressionLogistique

MAX_TEST_ERROR = 0.1


def check_test_error(classifier):
    for dataset_letter in ['A', 'B', 'C']:
        classifier.train(get_train_filename(dataset_letter))
        error = classifier.get_error(get_test_filename(dataset_letter))
        assert error < MAX_TEST_ERROR, f'{classifier.get_name()} {dataset_letter}: {error:.2f}'


class TestLoadDataMethods(unittest.TestCase):
    def test_main(self):
        assert load_data.main() is True


class TestRegressionLineaireMethods(unittest.TestCase):
    def test_main(self):
        my_classifier = RegressionLineaire()
        assert my_classifier.main() is True

    def test_error(self):
        check_test_error(RegressionLineaire())


class TestRegressionLogistiqueMethods(unittest.TestCase):
    def test_main(self):
        my_classifier = RegressionLogistique()
        assert my_classifier.main() is True

    def test_error(self):
        check_test_error(RegressionLogistique())


class TestLDAMethods(unittest.TestCase):
    def test_main(self):
        my_classifier = LDA()
        assert my_classifier.main() is True

    def test_error(self):
        check_test_error(LDA())


class TestQDAMethods(unittest.TestCase):
    def test_main(self):
        my_classifier = QDA()
        assert my_classifier.main() is True

    def test_error(self):
        check_test_error(QDA())


if __name__ == '__main__':
    unittest.main()
