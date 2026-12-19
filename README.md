# Classification binaire

[![Build status][Build image]][Build]
[![Code coverage][Codecov image]][Codecov]

[Build]: <https://github.com/woctezuma/Classification-binaire/actions>
[Build image]: <https://github.com/woctezuma/Classification-binaire/workflows/Python package/badge.svg?branch=master>
[Codecov]: https://codecov.io/gh/woctezuma/Classification-binaire
[Codecov image]: https://codecov.io/gh/woctezuma/Classification-binaire/branch/master/graph/badge.svg

Implémentations pédagogiques de classifieurs binaires en NumPy, avec visualisation,
validation croisée stratifiée et rapport de métriques.

## Installation

Python 3.11 ou plus récent est requis.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Il est aussi possible d'installer uniquement les dépendances avec
`python -m pip install -r requirements-dev.txt`.

## Modèles

1. [Régression linéaire](RegressionLineaire.py), ajustée par moindres carrés.
2. [Régression logistique](RegressionLogistique.py), avec pénalisation L2 et contrôle
   explicite de convergence.
3. [Linear Discriminant Analysis](LDA.py), avec covariance pooled régularisable.
4. [Quadratic Discriminant Analysis](QDA.py), avec décompositions propres des
   covariances et frontière quadratique par contour.

## Utilisation en ligne de commande

Chaque classifieur peut être exécuté depuis n'importe quel répertoire :

```bash
python LDA.py --datasets A B C --output-dir artifacts/figures
python RegressionLogistique.py --datasets A --output-dir artifacts/figures
```

Le rapport complet utilise uniquement les données d'entraînement pour la validation
croisée, puis évalue chaque modèle sur le jeu de test :

```bash
classification-binaire-compare --datasets A B C --folds 5 \
  --output-dir artifacts/comparison
```

Sans installation editable, la commande équivalente est
`python compare_models.py --datasets A B C --folds 5`.

Le dossier de sortie contient :

- `metrics.csv` : erreur, balanced accuracy, rappels par classe, average precision,
  comptages TN/FP/FN/TP et résultats de validation croisée ;
- des courbes précision-rappel et des frontières de décision en PNG ;
- une baseline `Majorite` qui prédit toujours la classe majoritaire de l'entraînement.

Par défaut, les artefacts sont écrits dans `artifacts/` sous le répertoire courant.

## API Python

```python
from LDA import LDA
from load_data import get_test_filename, get_train_filename, read_dataset

X_train, y_train = read_dataset(get_train_filename('A'))
X_test, y_test = read_dataset(get_test_filename('A'))

model = LDA(reg_covar=1e-6).fit(X_train, y_train)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
error = model.score(X_test, y_test)
```

`predict_proba` retourne deux colonnes, correspondant aux classes 0 et 1. Pour la
régression linéaire, il s'agit de scores bornés dans `[0, 1]`, pas de probabilités
calibrées. `score` et la méthode compatible `get_error` ne remplacent pas les
données d'entraînement stockées dans le modèle.

Les anciens points d'entrée `train(filename)`, `get_error(filename)`, `main()` et
`display_figure(output_name)` restent disponibles.

## Données

Le format, les effectifs et la source des datasets sont documentés dans
[data/README.md](data/README.md).

## Vérification

```bash
pytest
flake8 . --count --statistics
pytest --cov=./ --cov-branch --cov-report=term-missing --cov-report=xml
```

Les tests sont découverts automatiquement, utilisent des dossiers temporaires pour
les figures et couvrent les calculs numériques, les erreurs d'entrée, la convergence,
les chemins hors du dépôt et le rapport complet. La couverture inclut les branches,
exclut les tests et doit atteindre au moins 85 %.

## Licence

Le code est distribué sous licence MIT. Voir [LICENSE](LICENSE) et les remarques
sur les données dans [data/README.md](data/README.md).
