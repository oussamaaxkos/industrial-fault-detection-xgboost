# Détection de défauts sur données de procédé industriel avec XGBoost

Projet de machine learning de bout en bout pour la détection de défauts de fabrication à partir de mesures de capteurs. Le modèle est un classifieur XGBoost entraîné sur le jeu de données réel SECOM (procédé de fabrication de semi-conducteurs), avec un pipeline reproductible : chargement, préprocessing sans fuite de données, recherche d'hyperparamètres, choix du seuil de décision, évaluation et export du modèle.

## Table des matières

1. [Contexte et objectifs](#1-contexte-et-objectifs)
2. [Jeu de données](#2-jeu-de-données)
3. [Méthodologie](#3-méthodologie)
4. [Structure du dépôt](#4-structure-du-dépôt)
5. [Installation](#5-installation)
6. [Utilisation](#6-utilisation)
7. [Configuration](#7-configuration)
8. [Résultats et artefacts produits](#8-résultats-et-artefacts-produits)
9. [Utiliser un autre jeu de données](#9-utiliser-un-autre-jeu-de-données)
10. [Limites et pistes d'amélioration](#10-limites-et-pistes-damélioration)
11. [Reproductibilité et qualité du code](#11-reproductibilité-et-qualité-du-code)
12. [Licence et références](#12-licence-et-références)

---

## 1. Contexte et objectifs

Dans l'industrie, un procédé de fabrication est instrumenté par des centaines de capteurs. Détecter tôt un lot défectueux permet de réduire les rebuts, d'orienter les contrôles qualité et de déclencher des actions de maintenance. Le problème est difficile pour trois raisons : les défauts sont rares, les mesures sont nombreuses et partiellement manquantes, et le procédé évolue dans le temps.

Objectifs du projet :

- construire un modèle de classification binaire (conforme / défectueux) basé sur XGBoost ;
- traiter correctement le fort déséquilibre de classes et les valeurs manquantes ;
- évaluer le modèle dans des conditions proches de la production (découpage chronologique, métriques adaptées aux événements rares) ;
- fournir une base de code propre, testée, configurable et réutilisable sur d'autres données industrielles.

## 2. Jeu de données

Le projet utilise le jeu de données **SECOM**, issu d'un procédé réel de fabrication de semi-conducteurs, publié sur le dépôt UCI Machine Learning Repository.

| Caractéristique | Valeur |
|---|---|
| Source | UCI Machine Learning Repository, dataset n° 179 |
| Domaine | Fabrication de semi-conducteurs |
| Observations | 1 567 lots, chacun horodaté |
| Variables | 590 mesures de capteurs (anonymisées) |
| Cible | Test final du lot : conforme (-1) ou défectueux (1), recodé en 0 / 1 |
| Défauts | 104 lots défectueux, soit environ 6,6 % |
| Valeurs manquantes | Oui, codées NaN |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0) |

Principales difficultés :

- **Déséquilibre de classes** : environ 14 lots conformes pour 1 défectueux.
- **Grande dimension** : 590 variables pour 1 567 observations.
- **Données de mauvaise qualité** : capteurs constants, capteurs quasi vides, valeurs manquantes dispersées.
- **Dérive temporelle** : le procédé évolue, ce qui impose une validation chronologique.

Le jeu de données n'est pas versionné dans le dépôt. Il est téléchargé par un script (voir [Utilisation](#6-utilisation)).

## 3. Méthodologie

Le pipeline est entièrement piloté par `configs/config.yaml`.

| Étape | Choix retenu | Justification |
|---|---|---|
| Profilage | Taille, taux de défauts, taux de valeurs manquantes, capteurs constants (`reports/data_profile.json`) | Documenter la qualité des données avant toute modélisation |
| Découpage | Chronologique 70 % / 15 % / 15 % (entraînement / validation / test) | Reproduit le déploiement réel (prédire le futur à partir du passé) et évite la fuite temporelle |
| Préprocessing | Suppression des capteurs constants et de ceux ayant plus de 50 % de valeurs manquantes, calculée sur l'entraînement uniquement | Pas de fuite de données ; XGBoost gère nativement les valeurs manquantes restantes, aucune imputation n'est nécessaire |
| Déséquilibre | `scale_pos_weight` = nombre de négatifs / nombre de positifs | Pondère les erreurs sur la classe rare sans rééchantillonner |
| Hyperparamètres | Recherche aléatoire (40 tirages par défaut), validation croisée à fenêtre extensible, score = précision moyenne (aire sous la courbe précision-rappel) | La validation croisée respecte la chronologie ; le score est adapté aux classes rares ; le filtre de colonnes est réajusté dans chaque pli |
| Entraînement final | Arrêt anticipé sur la logloss du jeu de validation (patience de 50 itérations) | Évite le surapprentissage. La logloss est plus stable que l'AUC ou l'AUC-PR quand la validation contient très peu de défauts |
| Seuil de décision | Maximisation du score F-bêta sur le jeu de validation (bêta = 1 par défaut) | Le seuil de 0,5 est inadapté aux classes déséquilibrées ; un bêta supérieur à 1 favorise la détection des défauts |
| Évaluation | Jeu de test jamais utilisé pour l'entraînement, l'arrêt anticipé ou le choix du seuil | Estimation non biaisée de la performance |
| Interprétation | Importance des variables par gain moyen | Identifier les capteurs les plus liés aux défauts |

Pourquoi ne pas utiliser l'exactitude (accuracy) : un modèle qui prédit toujours « conforme » obtient environ 93 % d'exactitude sur SECOM tout en ne détectant aucun défaut. Les métriques suivies sont donc :

- **ROC AUC** et **PR AUC** (précision moyenne), indépendantes du seuil ;
- **Précision** : part des alertes qui correspondent à de vrais défauts ;
- **Rappel** : part des vrais défauts détectés ;
- **F1** et **MCC** (coefficient de corrélation de Matthews), robustes au déséquilibre ;
- **Taux de fausses alarmes** : part des lots conformes signalés à tort, qui se traduit en contrôles inutiles.

## 4. Structure du dépôt

```
industrial-fault-detection-xgboost/
├── README.md
├── LICENSE
├── Makefile                      # Raccourcis : install, download, train, test, smoke
├── pyproject.toml                # Métadonnées du paquet et configuration pytest / ruff
├── requirements.txt              # Dépendances d'exécution
├── requirements-dev.txt          # Dépendances de développement
├── configs/
│   ├── config.yaml               # Configuration principale
│   └── synthetic.yaml            # Configuration du test de bout en bout (hérite de config.yaml)
├── data/
│   └── raw/                      # Données téléchargées (non versionnées)
├── models/                       # Modèles entraînés (non versionnés)
├── reports/                      # Métriques, figures et prédictions (non versionnés)
├── scripts/
│   ├── download_data.py          # Téléchargement du jeu de données SECOM
│   ├── train.py                  # Entraînement et rapports
│   ├── evaluate.py               # Réévaluation d'un modèle sauvegardé
│   ├── predict.py                # Prédiction sur de nouvelles mesures (CSV)
│   └── generate_synthetic.py     # Génération de données synthétiques pour tests rapides
├── src/
│   └── faultdet/
│       ├── config.py             # Chargement et validation de la configuration
│       ├── data.py               # Téléchargement, chargement, profilage, découpage
│       ├── features.py           # Filtre de colonnes (ajusté sur l'entraînement)
│       ├── model.py              # XGBoost, recherche d'hyperparamètres, seuil, ModelBundle
│       ├── evaluation.py         # Métriques et figures
│       ├── pipeline.py           # Workflows d'entraînement et d'évaluation
│       ├── synthetic.py          # Générateur de données de procédé synthétiques
│       └── utils.py              # Journalisation, graine aléatoire, JSON
└── tests/                        # Tests unitaires et d'intégration (pytest)
```

## 5. Installation

Prérequis : Python 3.9 ou supérieur.

```bash
git clone <url-du-depot>
cd industrial-fault-detection-xgboost

python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate

pip install -e ".[dev]"
```

L'installation en mode éditable (`-e`) rend le paquet `faultdet` importable depuis les scripts et les tests.

## 6. Utilisation

Chaque commande possède un raccourci `make` (Linux et macOS). Sous Windows, utiliser directement les commandes Python indiquées.

### 6.1 Télécharger les données

```bash
python scripts/download_data.py        # ou : make download
```

Les fichiers `secom.data` et `secom_labels.data` sont placés dans `data/raw/`. Si le téléchargement automatique échoue (réseau restreint, proxy), télécharger l'archive `secom.zip` depuis la [page UCI du jeu de données](https://archive.ics.uci.edu/dataset/179/secom) et extraire ces deux fichiers dans `data/raw/`.

### 6.2 Entraîner le modèle

```bash
python scripts/train.py                # ou : make train
python scripts/train.py --no-tuning    # entraînement rapide sans recherche d'hyperparamètres
```

Le script charge les données, les découpe, recherche les hyperparamètres, entraîne le modèle, choisit le seuil, évalue sur les jeux de validation et de test, puis écrit les artefacts dans `models/` et `reports/`.

### 6.3 Réévaluer un modèle sauvegardé

```bash
python scripts/evaluate.py --split test   # ou : make evaluate
```

### 6.4 Prédire sur de nouvelles mesures

```bash
python scripts/predict.py --input nouvelles_mesures.csv --output reports/predictions.csv
```

Le fichier d'entrée doit contenir les mêmes colonnes de capteurs que les données d'entraînement (`sensor_000` à `sensor_589` pour SECOM). L'ordre des colonnes n'a pas d'importance ; une colonne manquante provoque une erreur explicite. L'option `--id-column` conserve une colonne d'identifiant dans la sortie et `--threshold` remplace le seuil enregistré.

### 6.5 Vérifier l'installation sans télécharger de données

```bash
python scripts/generate_synthetic.py
python scripts/train.py --config configs/synthetic.yaml     # ou : make smoke
```

Cette commande génère un jeu de données de procédé synthétique (capteurs corrélés, dérive, valeurs manquantes, défauts rares) et exécute tout le pipeline. Elle valide l'environnement en quelques secondes ; elle ne remplace pas l'entraînement sur les données réelles.

### 6.6 Lancer les tests

```bash
python -m pytest                       # ou : make test
python -m ruff check src scripts tests # ou : make lint
```

## 7. Configuration

Tous les paramètres se trouvent dans `configs/config.yaml`. Un fichier de configuration peut hériter d'un autre avec la clé `extends` (voir `configs/synthetic.yaml`).

| Section | Paramètre | Rôle | Valeur par défaut |
|---|---|---|---|
| `project` | `seed` | Graine aléatoire globale | 42 |
| `data` | `dataset` | `secom` ou `custom` | `secom` |
| `split` | `strategy` | `temporal` ou `stratified` | `temporal` |
| `split` | `val_size`, `test_size` | Proportions des jeux de validation et de test | 0,15 / 0,15 |
| `preprocessing` | `max_missing_ratio` | Seuil de valeurs manquantes au-delà duquel un capteur est supprimé | 0,5 |
| `preprocessing` | `drop_constant` | Supprimer les capteurs constants | `true` |
| `model` | `n_estimators_max` | Nombre maximal d'arbres (l'arrêt anticipé fixe le nombre effectif) | 2000 |
| `model` | `early_stopping_rounds` | Patience de l'arrêt anticipé | 50 |
| `model` | `early_stopping_metric` | `logloss`, `auc` ou `aucpr` | `logloss` |
| `model` | `use_scale_pos_weight` | Compenser le déséquilibre de classes | `true` |
| `model` | `params` | Hyperparamètres par défaut, remplacés par ceux de la recherche si elle est active | voir fichier |
| `tuning` | `enabled`, `n_iter`, `cv_splits`, `scoring` | Recherche aléatoire d'hyperparamètres | actif, 40, 4, `average_precision` |
| `threshold` | `beta` | Bêta du score F-bêta pour le choix du seuil | 1,0 |
| `output` | `models_dir`, `reports_dir` | Dossiers de sortie | `models`, `reports` |

L'espace de recherche (profondeur, taux d'apprentissage, sous-échantillonnage, régularisation, etc.) est défini dans `src/faultdet/model.py` (`SEARCH_SPACE`).

## 8. Résultats et artefacts produits

Après un entraînement, les fichiers suivants sont générés :

| Fichier | Contenu |
|---|---|
| `models/model.joblib` | Modèle complet : filtre de colonnes, XGBoost, seuil de décision et métadonnées (versions des bibliothèques, itération optimale) |
| `models/xgb_model.json` | Modèle XGBoost au format natif, portable entre versions et langages |
| `reports/metrics.json` | Métriques sur les jeux d'entraînement, de validation et de test, matrice de confusion, seuil retenu |
| `reports/run_summary.json` | Configuration utilisée, hyperparamètres finaux, meilleurs candidats de la recherche, capteurs supprimés |
| `reports/data_profile.json` | Profil du jeu de données |
| `reports/feature_importance.csv` | Importance (gain) de chaque capteur retenu |
| `reports/predictions_test.csv` | Probabilité de défaut et prédiction pour chaque lot du jeu de test |
| `reports/figures/` | Courbes ROC et précision-rappel, matrices de confusion, importance des variables |

Tableau de synthèse à compléter après l'exécution sur SECOM (valeurs lues dans `reports/metrics.json`) :

| Jeu | ROC AUC | PR AUC | Précision | Rappel | F1 | MCC |
|---|---|---|---|---|---|---|
| Validation | à compléter | à compléter | à compléter | à compléter | à compléter | à compléter |
| Test | à compléter | à compléter | à compléter | à compléter | à compléter | à compléter |

Les valeurs exactes dépendent de la version des bibliothèques et du découpage. Avec un découpage 70 / 15 / 15, les jeux de validation et de test de SECOM ne contiennent chacun qu'une quinzaine de défauts : les métriques sont donc affectées d'une forte incertitude et doivent être interprétées avec prudence (voir section 10).

## 9. Utiliser un autre jeu de données

Le pipeline fonctionne avec n'importe quel fichier CSV de mesures numériques et d'une cible binaire. Dans `configs/config.yaml` :

```yaml
data:
  dataset: custom
  custom:
    path: data/raw/mon_fichier.csv
    target: defaut              # colonne cible
    positive_label: 1           # valeur qui désigne un défaut
    timestamp: date_mesure      # optionnel, utilisé pour le découpage chronologique
    drop_columns: [id_lot]      # colonnes à exclure des variables explicatives
```

Les colonnes non numériques sont ignorées avec un avertissement, les infinis sont convertis en valeurs manquantes et les caractères interdits par XGBoost dans les noms de colonnes sont remplacés. Sans colonne d'horodatage, le découpage chronologique suit l'ordre des lignes du fichier. D'autres jeux de données industriels adaptés : AI4I 2020 Predictive Maintenance, NASA C-MAPSS (après transformation en problème de classification).

## 10. Limites et pistes d'amélioration

Limites actuelles :

- **Peu de défauts** : 104 au total. Le jeu de validation (environ 15 défauts) rend le choix du seuil bruité, et le jeu de test rend les métriques peu précises.
- **Pas de réentraînement final** sur entraînement et validation réunis, afin de conserver un jeu de validation propre pour l'arrêt anticipé et le seuil.
- **Variables anonymisées** : l'importance des capteurs ne peut pas être reliée à des étapes physiques du procédé sans connaissance du domaine.
- **Probabilités non calibrées** : `scale_pos_weight` décale les probabilités ; seul leur classement et le seuil retenu ont un sens opérationnel.

Pistes d'amélioration :

- intervalles de confiance par bootstrap sur les métriques de test ;
- explications locales avec SHAP ;
- recherche bayésienne d'hyperparamètres (Optuna) ;
- seuil basé sur un coût métier explicite (coût d'un défaut non détecté contre coût d'une fausse alarme) ;
- calibration des probabilités (régression isotonique ou de Platt) ;
- surveillance de la dérive des données en production ;
- exposition du modèle via une API de scoring.

## 11. Reproductibilité et qualité du code

- Graine aléatoire unique définie dans la configuration ; les versions des bibliothèques sont enregistrées avec chaque modèle.
- Préprocessing et sélection de colonnes ajustés uniquement sur l'entraînement, y compris à l'intérieur de la validation croisée.
- Découpage chronologique avec conservation des indices d'origine, ce qui permet de relier chaque prédiction à sa ligne source.
- Validation de la configuration au chargement, messages d'erreur explicites (colonnes manquantes, jeu de données trop petit, classe unique dans un sous-ensemble).
- Suite de tests pytest couvrant le chargement, le découpage, le préprocessing, le seuil, les métriques et le pipeline complet.
- Sécurité : le format `joblib` repose sur `pickle`. Ne charger que des modèles de source fiable ; le fichier `xgb_model.json` est le format d'échange sûr.

## 12. Licence et références

Code distribué sous licence MIT (voir `LICENSE`).

Jeu de données : McCann, M. et Johnston, A. (2008). *SECOM* [jeu de données]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 (licence CC BY 4.0).

Algorithme : Chen, T. et Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
