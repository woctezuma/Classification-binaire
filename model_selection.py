import numpy as np

from metrics import balanced_accuracy


def stratified_kfold(y, n_splits=5, random_state=42):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0 or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError('y must be a non-empty binary 1D array.')
    if n_splits < 2:
        raise ValueError('n_splits must be at least 2.')

    class_counts = [int(np.sum(y == label)) for label in [0.0, 1.0]]
    if min(class_counts) < n_splits:
        raise ValueError(
            f'n_splits={n_splits} exceeds the smallest class count '
            f'{min(class_counts)}.',
        )

    generator = np.random.default_rng(random_state)
    validation_folds = [[] for _ in range(n_splits)]
    for label in [0.0, 1.0]:
        indices = np.flatnonzero(y == label)
        generator.shuffle(indices)
        for fold, part in enumerate(np.array_split(indices, n_splits)):
            validation_folds[fold].extend(part.tolist())

    all_indices = np.arange(len(y))
    splits = []
    for validation in validation_folds:
        validation = np.array(sorted(validation), dtype=int)
        training = np.setdiff1d(all_indices, validation)
        splits.append((training, validation))
    return splits


def cross_validate(model_factory, X, y, n_splits=5, random_state=42):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError('X must be 2D and have the same number of rows as y.')

    errors = []
    balanced_accuracies = []
    for training, validation in stratified_kfold(y, n_splits, random_state):
        model = model_factory()
        model.fit(X[training], y[training])
        predictions = model.predict(X[validation])
        errors.append(float(np.mean(predictions != y[validation])))
        balanced_accuracies.append(
            balanced_accuracy(y[validation], predictions)
        )

    return {
        'error_mean': float(np.mean(errors)),
        'error_std': float(np.std(errors)),
        'balanced_accuracy_mean': float(np.mean(balanced_accuracies)),
        'errors': errors,
        'balanced_accuracies': balanced_accuracies,
    }
