import csv

from compare_models import CSV_FIELDS, run_comparison


def test_comparison_report_contains_metrics_and_plots(tmp_path, capsys):
    rows = run_comparison(
        dataset_letters=['A'],
        n_splits=3,
        random_state=5,
        output_dir=tmp_path,
    )

    assert len(rows) == 5
    assert {row['model'] for row in rows} == {
        'Majorite',
        'RegressionLineaire',
        'RegressionLogistique',
        'LDA',
        'QDA',
    }
    for row in rows:
        assert 0.0 <= row['cv_error_mean'] <= 1.0
        assert 0.0 <= row['test_error'] <= 1.0
        assert 0.0 <= row['test_balanced_accuracy'] <= 1.0
        assert 0.0 <= row['pr_auc'] <= 1.0
        assert row['tn'] + row['fp'] + row['fn'] + row['tp'] == 1500
        if row['model'] != 'Majorite':
            assert row['test_error'] < 0.1

    baseline = next(row for row in rows if row['model'] == 'Majorite')
    assert baseline['recall_1'] == 0.0
    assert baseline['test_balanced_accuracy'] == 0.5

    with (tmp_path / 'metrics.csv').open(encoding='utf-8', newline='') as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == CSV_FIELDS
        assert len(list(reader)) == 5

    assert len(list(tmp_path.glob('*.pr.png'))) == 5
    assert len(list(tmp_path.glob('classificationA.test.*.png'))) == 4
    assert 'Dataset | Modèle' in capsys.readouterr().out
