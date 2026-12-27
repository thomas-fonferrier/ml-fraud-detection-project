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


## 4. Analyse exploratoire univariée

L'analyse a été approfondie en comparant les transactions avec
`FlagImpaye = 0` et `FlagImpaye = 1`, notamment à l'aide des moyennes,
médianes, distributions et taux par groupes.

### 4.1 Ancienneté du client (`D2CB`)

`D2CB` correspond à la durée de connaissance du client par son
identifiant bancaire, en jours, avec une durée plafonnée à deux ans pour
des raisons légales.

Les taux d'impayés calculés par tranche montrent une association entre
faible ancienneté et taux d'impayés plus élevé :

  Tranche de `D2CB`     Nombre de transactions   Taux d'impayés
  ------------------- ------------------------ ----------------
  (-1, 30\]                            861 400           1,07 %
  (30, 90\]                            149 952           1,42 %
  (90, 180\]                           208 956           0,90 %
  (180, 365\]                          505 457           0,61 %
  (365, 730\]                        2 105 340           0,33 %

Le taux global est d'environ 0,61 %. Le taux est particulièrement élevé
pour les clients connus depuis 30 à 90 jours (1,42 %), puis diminue
globalement avec l'ancienneté. La relation n'est donc pas strictement
décroissante sur les premières tranches.

## 4.2 Variables de verifiances
On remaque que le taux d'imapyé à l'air dêtre fortement liée au nombres de transactions réalisées la même journée. 

# 5 Analyse bivariée
Des analyses croisées ont été engagées afin d'étudier les taux d'impayés
selon deux variables explicatives.

Une fonction
`analyse_bivariee(df, var_ligne, var_colonne, cible="FlagImpaye")` a été
préparée pour automatiser ces analyses. Elle :

-   regroupe les données selon deux variables ;
-   calcule les effectifs, le nombre d'impayés, le taux et le lift ;
-   construit une heatmap des taux ;
-   affiche dans chaque cellule le taux d'impayés et l'effectif
    correspondant ;
-   retourne le tableau récapitulatif pour permettre un tri ou un
    filtrage complémentaire.

Cette fonction pourra être réutilisée pour d'autres croisements, par
exemple `Montant` et `VerifianceCPT1`, ou `ScoringFP2` et `D2CB`, à
condition de créer au préalable des tranches adaptées pour les variables
numériques continues.

