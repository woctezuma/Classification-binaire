# Données

## Format

Chaque fichier est un texte sans en-tête, avec trois colonnes séparées par des
tabulations : `x1`, `x2` et `y`. Les deux premières colonnes sont des nombres
flottants et `y` est l'étiquette binaire `0` ou `1`.

| Dataset | Fichier | Ligne 0 | Ligne 1 | Total |
| --- | --- | ---: | ---: | ---: |
| A | `classificationA.train` | 100 | 50 | 150 |
| A | `classificationA.test` | 1 000 | 500 | 1 500 |
| B | `classificationB.train` | 150 | 150 | 300 |
| B | `classificationB.test` | 1 000 | 1 000 | 2 000 |
| C | `classificationC.train` | 150 | 250 | 400 |
| C | `classificationC.test` | 1 000 | 2 000 | 3 000 |

Les datasets A et C sont déséquilibrés : le taux d'erreur doit donc être lu avec
les rappels par classe, la balanced accuracy et la matrice de confusion produites
par le rapport de comparaison.

## Source

Référence du dépôt d'origine : [homework #1](https://imagine.enpc.fr/~obozinsg/teaching/mva_gm/fall2017/).

La licence MIT couvre le code. Consulter la source ci-dessus pour les conditions
de réutilisation des données, qui ne sont pas documentées dans ce dépôt.
