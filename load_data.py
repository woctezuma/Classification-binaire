import csv
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / 'data'
if not DATA_DIR.is_dir():
    DATA_DIR = Path(sys.prefix) / 'share' / 'classification-binaire' / 'data'
PLOT_SUFFIXES = {
    'RegressionLineaire': 'RegLin',
    'RegressionLogistique': 'RegLog',
    'LDA': 'LDA',
    'QDA': 'QDA',
}


def get_dataset_path(dataset_letter):
    letter = str(dataset_letter).upper()
    if letter not in {'A', 'B', 'C'}:
        raise ValueError(f'Unknown dataset: {dataset_letter!r}; expected A, B, or C.')
    return str(DATA_DIR / f'classification{letter}')


def get_train_filename(dataset_letter='A'):
    return get_dataset_path(dataset_letter) + '.train'


def get_test_filename(dataset_letter='A'):
    return get_dataset_path(dataset_letter) + '.test'


def get_plot_suffixe(class_name=''):
    suffix = PLOT_SUFFIXES.get(class_name, '')
    return f'{f".{suffix}" if suffix else ""}.png'


def read_dataset(filename, sep='\t'):
    path = Path(filename)
    rows = []
    with path.open(encoding='utf-8', newline='') as file:
        reader = csv.reader(file, delimiter=sep)
        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) != 3:
                raise ValueError(
                    f'{path}:{line_number}: expected 3 columns, got {len(row)}.',
                )
            try:
                rows.append([float(value) for value in row])
            except ValueError as error:
                raise ValueError(
                    f'{path}:{line_number}: all columns must be numeric.',
                ) from error

    if not rows:
        raise ValueError(f'{path}: no data rows found.')

    data = np.asarray(rows, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError(f'{path}: all values must be finite.')

    X = data[:, :-1].copy()
    y = data[:, -1].copy()
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError(f'{path}: labels must be either 0 or 1.')
    return X, y


def main():
    for dataset_letter in ['A', 'B', 'C']:
        for text in [
            get_dataset_path(dataset_letter),
            get_train_filename(dataset_letter),
            get_test_filename(dataset_letter),
            get_plot_suffixe(''),
        ]:
            print(text)
    return True


if __name__ == '__main__':
    main()
