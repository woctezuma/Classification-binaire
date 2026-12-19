import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import load_data
from load_data import (
    DATA_DIR,
    PROJECT_ROOT,
    get_test_filename,
    get_train_filename,
    read_dataset,
)


def test_dataset_paths_are_absolute_and_exist():
    for letter in 'ABC':
        for filename in [get_train_filename(letter), get_test_filename(letter)]:
            path = Path(filename)
            assert path.is_absolute()
            assert path.is_file()


def test_read_dataset_has_expected_shape_and_labels(training_data):
    X, y = training_data
    assert X.ndim == 2
    assert X.shape[1] == 2
    assert len(X) == len(y)
    assert set(np.unique(y)) == {0.0, 1.0}


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match='Unknown dataset'):
        load_data.get_dataset_path('D')


@pytest.mark.parametrize(
    ('content', 'message'),
    [
        ('', 'no data rows'),
        ('1\t2\n', 'expected 3 columns'),
        ('1\tinvalid\t1\n', 'must be numeric'),
        ('nan\t2\t1\n', 'must be finite'),
        ('1\t2\t2\n', 'labels must be either 0 or 1'),
    ],
)
def test_read_dataset_rejects_invalid_files(tmp_path, content, message):
    path = tmp_path / 'invalid.data'
    path.write_text(content, encoding='utf-8')
    with pytest.raises(ValueError, match=message):
        read_dataset(path)


def test_load_data_main(capsys):
    assert load_data.main() is True
    assert 'classificationA.train' in capsys.readouterr().out


def test_script_runs_outside_repository_root(tmp_path):
    output_dir = tmp_path / 'figures'
    environment = os.environ.copy()
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / 'LDA.py'),
            '--datasets',
            'A',
            '--output-dir',
            str(output_dir),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert len(list(output_dir.glob('*.png'))) == 2
    assert not list(DATA_DIR.glob('*.png'))
