# Détection de fraudes sur chèques

Projet M2 SISE — Fouille de Données Massives.
Classification de transactions déséquilibrées, avec suivi des expériences via MLflow.

## Prérequis

- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
uv sync
```

`uv` lit `pyproject.toml` et `uv.lock`, installe Python 3.12 si besoin, puis crée `.venv`.

## Données

Placer le fichier CSV dans `data/raw/`.
Le nom attendu est défini dans `config.yaml` (`data.raw_path`).

Le découpage est temporel :

- apprentissage : 2017-02-01 → 2017-08-31
- test : 2017-09-01 → 2017-11-30

`CodeDecision` ne doit pas être utilisée pour prédire.

## Lancer une expérience

```bash
uv run python -m src.train --model random_forest
uv run mlflow ui --backend-store-uri mlruns
```

L'interface MLflow est ensuite disponible sur http://127.0.0.1:5000.

Pour ouvrir le notebook d'exploration :

```bash
uv run jupyter notebook notebooks/01_exploration.ipynb
```

## Travail en binôme

Chacun lance `uv sync` à partir de `uv.lock`, afin d'avoir les mêmes versions.
Le code se partage via Git. MLflow garde l'historique des runs en local.

Si vous voulez un historique MLflow commun, pointez `mlflow.tracking_uri` vers un serveur partagé.

## Objectifs

1. Maximiser la F-mesure sur `FlagImpaye`.
2. Maximiser la marge de l'enseigne selon la matrice de coûts du sujet.
