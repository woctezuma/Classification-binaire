# Classification binaire

[![Build status][Build image]][Build]
[![Code coverage][Codecov image]][Codecov]

  [Build]: <https://github.com/woctezuma/Classification-binaire/actions>
  [Build image]: <https://github.com/woctezuma/Classification-binaire/workflows/Python package/badge.svg?branch=master>

  [Codecov]: https://codecov.io/gh/woctezuma/Classification-binaire
  [Codecov image]: https://codecov.io/gh/woctezuma/Classification-binaire/branch/master/graph/badge.svg

## Utilisation

```bash
pip install -r requirements.txt
pytest tests.py
```

Chaque classifieur peut aussi être exécuté individuellement, par exemple `python LDA.py`.

## Modèle discriminatif

1. [Régression linéaire](RegressionLineaire.py)
2. [Régression logistique](RegressionLogistique.py)

## Modèle génératif

1. [Linear Discriminant Analysis](LDA.py)
2. [Quadratic Discriminant Analysis](QDA.py)
