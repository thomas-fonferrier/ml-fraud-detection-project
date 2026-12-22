# Trace du projet

Résumé des étapes menées jusqu'ici pour le projet de détection de fraudes sur chèques.

## 1. Création de l'arborescence

Mise en place d'une structure Python minimale, pensée pour un travail en binôme et un suivi d'expériences avec MLflow :

- `data/raw/` : données brutes
- `data/processed/` : données préparées
- `notebooks/` : exploration
- `src/` : code réutilisable (`config.py`, `data.py`, `metrics.py`, `train.py`)
- `reports/figures/` : figures du dossier
- `config.yaml` : chemins, split temporel, colonnes à exclure
- `pyproject.toml`, `uv.lock`, `.python-version` : environnement géré avec `uv`

Les données sources ont ensuite été ajoutées via Git LFS dans `data/raw/guillaume.txt`. Le fichier est un CSV séparé par `;`, avec des décimales à virgule.

## 2. Création de `src/data.py`

`src/data.py` centralise le chargement et la préparation des données.

Fonctions principales :

- `load_raw()` : lit le fichier brut puis encode les colonnes
- `encode_dataframe()` : nettoie le tableau et convertit les types
- `temporal_split()` : découpe train / validation / test selon les dates du sujet
- `make_xy()` : sépare les features `X` et la cible `FlagImpaye`

Lors de l'encodage :

- suppression d'un en-tête répété au milieu du fichier
- suppression des doublons exacts
- conversion des colonnes `object` vers des types numériques ou `datetime`
- ajout de variables dérivées : `Mois`, `JourSemaine`, `HeureJour`
- exclusion de `CodeDecision`, `ZIBZIN` et `IDAvisAutorisationCheque` des features de prédiction

Le code a ensuite été simplifié pour rester lisible (`int` / `float`, fonctions plus directes). Un paramètre `use_zibzin` a été ajouté : s'il vaut `True`, `encode_dataframe()` crée `ZIBZIN_freq`, le nombre de transactions du même identifiant bancaire.

## 3. Exploration dans `notebooks/01_exploration.ipynb`

Le notebook charge `data/raw/guillaume.txt`, affiche un aperçu et `df.info()`. Presque toutes les colonnes arrivaient en `object` à cause de types mélangés.

L'encodage via `encode_dataframe()` a ensuite permis d'obtenir un tableau typé, puis de construire `X` et `y`. Après nettoyage, le taux de fraude observé est d'environ 0,6 %.

Une cellule compare enfin les `ZIBZIN` des transactions frauduleuses et des bonnes transactions :

- les identifiants ont la même forme dans les deux classes (25 caractères, commençant par `A`)
- le préfixe ne sépare pas clairement fraudes et non-fraudes
- certains `ZIBZIN` apparaissent dans les deux classes
- une partie des comptes frauduleux a aussi des transactions normales, et plusieurs comptes concentrent plusieurs fraudes

Conclusion provisoire : le `ZIBZIN` brut n'est pas discriminant à lui seul. L'historique du compte, par exemple via `ZIBZIN_freq`, est plus informatif.
