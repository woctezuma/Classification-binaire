import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LDA import LDA
from Modele import Modele
from QDA import QDA
from RegressionLineaire import RegressionLineaire
from RegressionLogistique import RegressionLogistique
from load_data import (
    get_plot_suffixe,
    get_test_filename,
    get_train_filename,
    read_dataset,
)
from metrics import binary_pr_curve, classification_metrics
from model_selection import cross_validate


class MajorityClassifier:
    def fit(self, X, y):
        self.prior_ = float(np.mean(y))
        self.majority_ = float(self.prior_ >= 0.5)
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_)

    def predict_proba(self, X):
        probabilities = np.array([1.0 - self.prior_, self.prior_])
        return np.tile(probabilities, (len(X), 1))


MODEL_FACTORIES = {
    'Majorite': MajorityClassifier,
    'RegressionLineaire': RegressionLineaire,
    'RegressionLogistique': RegressionLogistique,
    'LDA': LDA,
    'QDA': QDA,
}

CSV_FIELDS = [
    'dataset',
    'model',
    'cv_error_mean',
    'cv_error_std',
    'cv_balanced_accuracy_mean',
    'test_error',
    'test_balanced_accuracy',
    'recall_0',
    'recall_1',
    'pr_auc',
    'tn',
    'fp',
    'fn',
    'tp',
]


def _save_pr_curve(output_path, title, y_true, scores, average_precision):
    precision, recall, _ = binary_pr_curve(y_true, scores)
    figure = Figure(figsize=(7, 6))
    FigureCanvasAgg(figure)
    try:
        axis = figure.add_subplot(111)
        axis.plot(
            recall,
            precision,
            label=f'Average precision = {average_precision:.3f}',
        )
        axis.set_title(title)
        axis.set_xlabel('Rappel')
        axis.set_ylabel('Précision')
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.05)
        axis.grid(alpha=0.2)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_path, dpi=120)
    finally:
        figure.clear()


def run_comparison(
    dataset_letters=('A', 'B', 'C'),
    n_splits=5,
    random_state=42,
    output_dir=None,
):
    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path.cwd() / 'artifacts' / 'comparison'
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for dataset_letter in dataset_letters:
        X_train, y_train = read_dataset(get_train_filename(dataset_letter))
        X_test, y_test = read_dataset(get_test_filename(dataset_letter))

        for model_name, model_factory in MODEL_FACTORIES.items():
            validation = cross_validate(
                model_factory,
                X_train,
                y_train,
                n_splits=n_splits,
                random_state=random_state,
            )
            model = model_factory().fit(X_train, y_train)
            predictions = model.predict(X_test)
            scores = model.predict_proba(X_test)[:, 1]
            metrics = classification_metrics(y_test, predictions, scores)
            row = {
                'dataset': dataset_letter,
                'model': model_name,
                'cv_error_mean': validation['error_mean'],
                'cv_error_std': validation['error_std'],
                'cv_balanced_accuracy_mean': validation[
                    'balanced_accuracy_mean'
                ],
                'test_error': metrics['error'],
                'test_balanced_accuracy': metrics['balanced_accuracy'],
                'recall_0': metrics['recall_0'],
                'recall_1': metrics['recall_1'],
                'pr_auc': metrics['pr_auc'],
                'tn': metrics['tn'],
                'fp': metrics['fp'],
                'fn': metrics['fn'],
                'tp': metrics['tp'],
            }
            rows.append(row)

            prefix = f'classification{dataset_letter}.{model_name}'
            _save_pr_curve(
                output_dir / f'{prefix}.pr.png',
                f'{dataset_letter} — {model_name}',
                y_test,
                scores,
                metrics['pr_auc'],
            )
            if isinstance(model, Modele):
                model.display_figure(
                    output_dir / (
                        f'classification{dataset_letter}.test'
                        f'{get_plot_suffixe(model.get_name())}'
                    ),
                    X=X_test,
                    Y=y_test,
                )

    with (output_dir / 'metrics.csv').open(
        'w',
        encoding='utf-8',
        newline='',
    ) as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(
        'Dataset | Modèle | CV erreur | Test erreur | BA test | '
        'Rappel 0 | Rappel 1 | PR AUC'
    )
    for row in rows:
        print(
            f"{row['dataset']:>7} | {row['model']:<20} | "
            f"{row['cv_error_mean']:.4f} | {row['test_error']:.4f} | "
            f"{row['test_balanced_accuracy']:.4f} | "
            f"{row['recall_0']:.4f} | {row['recall_1']:.4f} | "
            f"{row['pr_auc']:.4f}"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description='Compare classifiers with training-only cross-validation.',
    )
    parser.add_argument(
        '--datasets',
        nargs='+',
        choices=['A', 'B', 'C'],
        default=['A', 'B', 'C'],
    )
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path.cwd() / 'artifacts' / 'comparison',
    )
    arguments = parser.parse_args()
    run_comparison(
        dataset_letters=arguments.datasets,
        n_splits=arguments.folds,
        random_state=arguments.random_state,
        output_dir=arguments.output_dir,
    )


if __name__ == '__main__':
    main()
