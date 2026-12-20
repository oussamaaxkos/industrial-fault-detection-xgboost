# Détection de défauts sur données de procédé industriel avec XGBoost

Projet de machine learning de bout en bout pour la détection de défauts de fabrication à partir de mesures de capteurs. Le modèle de référence est un classifieur XGBoost entraîné sur le jeu de données réel SECOM, comparé à d'autres familles de modèles (régression logistique, forêts aléatoires) (procédé de fabrication de semi-conducteurs), avec un pipeline reproductible : chargement, préprocessing sans fuite de données, recherche d'hyperparamètres, choix du seuil de décision, évaluation et export du modèle.

> **Statut : projet en cours de développement. Le modèle est en cours d'optimisation et ses performances actuelles sont encore insuffisantes (voir les [résultats](#résultats-sur-secom)).**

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
- comparer plusieurs familles de modèles avec un protocole identique et chronologique, afin de choisir la méthodologie sur des critères solides ;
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
| Sélection de capteurs | Conservation des 40 capteurs les plus informatifs (gain d'un petit modèle XGBoost peu profond), recalculée sur l'entraînement uniquement et dans chaque pli de la validation croisée | Avec une centaine de défauts pour 590 capteurs, un modèle complexe mémorise le bruit ; réduire la dimension limite le surapprentissage |
| Filtre de dérive (optionnel, désactivé par défaut) | Comparaison de la distribution de chaque capteur entre la première et la seconde moitié des lots d'entraînement (statistique de Kolmogorov-Smirnov, ou variation du taux de valeurs manquantes) ; suppression des capteurs au-dessus d'un seuil, dans la limite de 50 % des capteurs | Le procédé change au cours du temps : les relations apprises sur un capteur qui dérive ne valent plus pour les lots futurs. À valider par l'évaluation glissante |
| Déséquilibre | `scale_pos_weight` = nombre de négatifs / nombre de positifs | Pondère les erreurs sur la classe rare sans rééchantillonner |
| Hyperparamètres | Recherche aléatoire (40 tirages par défaut) dans un espace orienté vers des modèles simples et régularisés (arbres de profondeur 2 à 4, poids minimal élevé, forte pénalité L2), validation croisée à fenêtre extensible, score = précision moyenne (aire sous la courbe précision-rappel) | La validation croisée respecte la chronologie ; le score est adapté aux classes rares ; le préprocessing (filtre et sélection) est réajusté dans chaque pli |
| Entraînement final | Arrêt anticipé sur la logloss du jeu de validation (patience de 50 itérations) | Évite le surapprentissage. La logloss est plus stable que l'AUC ou l'AUC-PR quand la validation contient très peu de défauts |
| Seuil de décision | Maximisation du score F-bêta sur le jeu de validation (bêta = 1 par défaut) | Le seuil de 0,5 est inadapté aux classes déséquilibrées ; un bêta supérieur à 1 favorise la détection des défauts |
| Évaluation | Jeu de test jamais utilisé pour l'entraînement, l'arrêt anticipé ou le choix du seuil | Estimation non biaisée de la performance |
| Incertitude | Intervalles de confiance à 95 % par bootstrap (1 000 rééchantillonnages) sur les métriques de validation et de test | Avec une dizaine de défauts par jeu, les métriques ponctuelles sont très instables ; l'intervalle indique si un résultat se distingue du hasard |
| Comparaison de modèles | Quatre modèles (XGBoost, régression logistique, forêt aléatoire, extra trees) et un ensemble XGBoost + forêt (moyenne des probabilités). Évaluation chronologique glissante (5 blocs successifs), prédictions hors période regroupées, métriques indépendantes du seuil (ROC AUC, PR AUC), intervalles bootstrap, hyperparamètres par défaut identiques pour tous | Un seul jeu de test ne contient que quelques défauts et ne permet pas de classer des modèles ; regrouper les blocs multiplie le nombre de défauts évalués (environ 65 sur SECOM) |
| Interprétation | Importance des variables (gain pour XGBoost, coefficients pour la régression logistique, impureté pour les forêts) | Identifier les capteurs les plus liés aux défauts |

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
├── Makefile                      # Raccourcis : install, download, train, compare, experiments, diagnostics, test, smoke
├── pyproject.toml                # Métadonnées du paquet et configuration pytest / ruff
├── requirements.txt              # Dépendances d'exécution
├── requirements-dev.txt          # Dépendances de développement
├── configs/
│   ├── config.yaml               # Configuration principale
│   ├── secom_stratified.yaml     # Diagnostic : découpage aléatoire au lieu de chronologique
│   ├── secom_no_selection.yaml   # Ablation : sans sélection de capteurs
│   ├── secom_top_k_20.yaml       # Expérience : 20 capteurs sélectionnés
│   ├── secom_top_k_80.yaml       # Expérience : 80 capteurs sélectionnés
│   ├── secom_drift.yaml          # Expérience : filtre de dérive (seuil 0,30)
│   ├── secom_drift_strict.yaml   # Expérience : filtre de dérive plus strict (seuil 0,15)
│   └── synthetic.yaml            # Configuration du test de bout en bout (hérite de config.yaml)
├── data/
│   └── raw/                      # Données téléchargées (non versionnées)
├── models/                       # Modèles entraînés (non versionnés)
├── reports/                      # Métriques, figures et prédictions (non versionnés)
├── scripts/
│   ├── download_data.py          # Téléchargement du jeu de données SECOM
│   ├── train.py                  # Entraînement et rapports (option --model-type)
│   ├── compare_models.py         # Comparaison de modèles par évaluation chronologique glissante
│   ├── run_experiments.py        # Comparaison de plusieurs variantes du pipeline et de modèles
│   ├── evaluate.py               # Réévaluation d'un modèle sauvegardé
│   ├── predict.py                # Prédiction sur de nouvelles mesures (CSV)
│   └── generate_synthetic.py     # Génération de données synthétiques pour tests rapides
├── src/
│   └── faultdet/
│       ├── config.py             # Chargement et validation de la configuration
│       ├── data.py               # Téléchargement, chargement, profilage, découpage
│       ├── features.py           # Filtre de colonnes, filtre de dérive, sélection de capteurs (ajustés sur l'entraînement)
│       ├── model.py              # Modèles (XGBoost, régression logistique, forêts), recherche, seuil, ModelBundle
│       ├── backtest.py           # Évaluation chronologique glissante et comparaison de modèles
│       ├── evaluation.py         # Métriques, intervalles bootstrap et figures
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
python scripts/train.py --model-type random_forest   # autre modèle, résultats dans models/random_forest et reports/random_forest
```

Modèles disponibles (`--model-type` ou `model.type` dans la configuration) : `xgboost`, `logistic_regression`, `random_forest`, `extra_trees`, `ensemble` (moyenne des probabilités d'XGBoost et de la forêt aléatoire, sans recherche d'hyperparamètres). Les modèles autres que XGBoost reçoivent un préprocessing adapté (imputation par la médiane, et standardisation pour la régression logistique) et des poids de classes équilibrés.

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

### 6.7 Expériences de diagnostic

Deux configurations permettent de comprendre le comportement du modèle sur SECOM. Chacune écrit ses résultats dans un dossier séparé (`reports/stratified`, `reports/no_selection`) et n'écrase pas l'entraînement principal.

```bash
python scripts/train.py --config configs/secom_stratified.yaml --no-tuning
python scripts/train.py --config configs/secom_no_selection.yaml --no-tuning
# ou : make diagnostics
```

- `secom_stratified.yaml` remplace le découpage chronologique par un découpage aléatoire. Si les métriques sont nettement meilleures, l'écart s'explique par la dérive du procédé dans le temps. Ces chiffres ne doivent pas être présentés comme la performance attendue en production, car le découpage aléatoire laisse fuiter la dérive entre entraînement et test.
- `secom_no_selection.yaml` désactive la sélection de capteurs (ablation) pour mesurer ce qu'elle apporte.

### 6.8 Comparer plusieurs modèles

```bash
python scripts/compare_models.py       # ou : make compare
python scripts/compare_models.py --models xgboost random_forest --n-folds 6
```

Chaque modèle est entraîné sur le passé puis testé sur le bloc suivant, à 5 reprises (fenêtre extensible : 40 % des lots les plus anciens pour le premier entraînement, le reste découpé en 5 blocs successifs). Les prédictions hors période de tous les blocs sont regroupées, ce qui donne bien plus de défauts à évaluer qu'un seul jeu de test. Les résultats sont écrits dans `reports/comparison/` : `backtest_summary.csv`, `backtest_folds.csv`, `backtest.json` et `backtest_summary.md` (tableau prêt à coller dans le README).

Précautions de lecture :

- Les modèles sont comparés avec leurs hyperparamètres par défaut (pas de recherche), pour une comparaison rapide et équitable. Une fois le meilleur modèle choisi, lancer `train.py --model-type <modele>` avec la recherche d'hyperparamètres.
- Seules des métriques indépendantes du seuil sont calculées (ROC AUC, PR AUC).
- Les intervalles bootstrap traitent les lots comme indépendants. Les lots consécutifs sont en réalité corrélés : les intervalles sont donc plutôt optimistes. Un modèle n'est retenu que si la borne basse de son AUC dépasse nettement 0,5 et si ses résultats restent stables d'un bloc à l'autre (écart-type de l'AUC par pli).
- Le choix du modèle se fait sur cette comparaison, jamais sur le jeu de test final.

### 6.9 Comparer des variantes du pipeline

```bash
python scripts/run_experiments.py      # ou : make experiments
python scripts/run_experiments.py --models xgboost ensemble --configs configs/config.yaml configs/secom_drift.yaml
```

Le script évalue chaque configuration avec le protocole de la section 6.8 et rassemble tous les résultats dans un seul tableau (`reports/experiments/experiments_summary.md`, plus les versions CSV et JSON). Par défaut, il compare la configuration principale, l'absence de sélection de capteurs, 20 et 80 capteurs sélectionnés, et le filtre de dérive (seuils 0,30 et 0,15), pour XGBoost, la forêt aléatoire et l'ensemble. Compter une dizaine de minutes sur Colab.

Précautions de lecture :

- Comparer une quinzaine de variantes sur les mêmes données avantage la meilleure : son score est légèrement optimiste. Une variante n'est retenue que si son avance dépasse nettement la largeur des intervalles et si elle reste stable d'un bloc à l'autre.
- Le filtre de dérive suppose que les lots d'entraînement sont dans l'ordre chronologique, ce qui est le cas avec le découpage `temporal`. Les logs indiquent combien de capteurs sont retirés (`Drift filter: ... removed`). Si aucun capteur n'est retiré, le seuil `max_ks` est trop haut pour ces données : comparer avec la variante stricte.
- `run_summary.json` d'un entraînement avec filtre de dérive contient les 20 capteurs les plus dérivants et leur score.

## 7. Configuration

Tous les paramètres se trouvent dans `configs/config.yaml`. Un fichier de configuration peut hériter d'un autre avec la clé `extends` (voir `configs/synthetic.yaml` et les configurations de diagnostic).

| Section | Paramètre | Rôle | Valeur par défaut |
|---|---|---|---|
| `project` | `seed` | Graine aléatoire globale | 42 |
| `data` | `dataset` | `secom` ou `custom` | `secom` |
| `split` | `strategy` | `temporal` ou `stratified` | `temporal` |
| `split` | `val_size`, `test_size` | Proportions des jeux de validation et de test | 0,15 / 0,15 |
| `preprocessing` | `max_missing_ratio` | Seuil de valeurs manquantes au-delà duquel un capteur est supprimé | 0,5 |
| `preprocessing` | `drop_constant` | Supprimer les capteurs constants | `true` |
| `preprocessing` | `drift_filter.enabled`, `drift_filter.max_ks`, `drift_filter.max_drop_ratio` | Supprimer les capteurs dont la distribution dérive dans le temps | `false`, 0,3, 0,5 |
| `preprocessing` | `feature_selection.enabled`, `feature_selection.top_k` | Ne conserver que les `top_k` capteurs les plus informatifs (ajusté sur l'entraînement) | `true`, 40 |
| `model` | `type` | Modèle entraîné : `xgboost`, `logistic_regression`, `random_forest`, `extra_trees` ou `ensemble` | `xgboost` |
| `model` | `ensemble.xgboost_n_estimators` | Nombre d'arbres du membre XGBoost de l'ensemble | 200 |
| `model` | `other_params` | Hyperparamètres par défaut des modèles autres que XGBoost (`params` concerne XGBoost) | voir fichier |
| `model` | `n_estimators_max` | Nombre maximal d'arbres (l'arrêt anticipé fixe le nombre effectif) | 2000 |
| `model` | `early_stopping_rounds` | Patience de l'arrêt anticipé | 50 |
| `model` | `early_stopping_metric` | `logloss`, `auc` ou `aucpr` | `logloss` |
| `model` | `use_scale_pos_weight` | Compenser le déséquilibre de classes | `true` |
| `model` | `params` | Hyperparamètres par défaut, remplacés par ceux de la recherche si elle est active | voir fichier |
| `tuning` | `enabled`, `n_iter`, `cv_splits`, `scoring` | Recherche aléatoire d'hyperparamètres | actif, 40, 4, `average_precision` |
| `threshold` | `beta` | Bêta du score F-bêta pour le choix du seuil | 1,0 |
| `evaluation` | `bootstrap.enabled`, `bootstrap.n_boot`, `bootstrap.confidence` | Intervalles de confiance bootstrap sur les jeux de validation et de test | `true`, 1000, 0,95 |
| `backtest` | `models`, `n_folds`, `initial_train_fraction`, `xgboost_n_estimators` | Paramètres de la comparaison par évaluation glissante | 5 modèles, 5, 0,4, 200 |
| `output` | `models_dir`, `reports_dir` | Dossiers de sortie | `models`, `reports` |

L'espace de recherche (profondeur, taux d'apprentissage, sous-échantillonnage, régularisation, etc.) est défini dans `src/faultdet/model.py` (`SEARCH_SPACE`).

## 8. Résultats et artefacts produits

Après un entraînement, les fichiers suivants sont générés :

| Fichier | Contenu |
|---|---|
| `models/model.joblib` | Modèle complet : préprocessing (filtre et sélection de capteurs), XGBoost, seuil de décision et métadonnées (versions des bibliothèques, itération optimale) |
| `models/xgb_model.json` | Modèle XGBoost au format natif, portable entre versions et langages |
| `reports/metrics.json` | Métriques sur les jeux d'entraînement, de validation et de test, matrice de confusion, seuil retenu, intervalles bootstrap (validation et test) |
| `reports/run_summary.json` | Configuration utilisée, hyperparamètres finaux, meilleurs candidats de la recherche, capteurs supprimés, capteurs sélectionnés |
| `reports/data_profile.json` | Profil du jeu de données |
| `reports/feature_importance.csv` | Importance (gain) de chaque capteur retenu |
| `reports/predictions_test.csv` | Probabilité de défaut et prédiction pour chaque lot du jeu de test |
| `reports/comparison/` | Résultats de `compare_models.py` : tableau récapitulatif, résultats par pli, version JSON et tableau Markdown |
| `reports/figures/` | Courbes ROC et précision-rappel, matrices de confusion, importance des variables |

### **PROJET EN COURS DE DÉVELOPPEMENT : OPTIMISATION DU MODÈLE EN COURS**

**Le défi actuel est d'améliorer les performances de détection du modèle. Avec un découpage chronologique strict, le jeu de test final ne se distingue pas du hasard, et l'évaluation glissante ne montre qu'un signal modeste (AUC groupée de 0,64 pour le meilleur modèle) : les résultats ci-dessous sont un point de départ, pas un résultat final.**

### Résultats sur SECOM

**Première exécution (référence)** : découpage chronologique, sans sélection de capteurs, 444 capteurs conservés après filtrage, 93 arbres. Jeux de validation et de test : 17 et 9 défauts.

| Jeu | ROC AUC | PR AUC | Précision | Rappel | F1 | MCC |
|---|---|---|---|---|---|---|
| Entraînement | 1,000 | 1,000 | 0,119 | 1,000 | 0,212 | 0,226 |
| Validation | 0,521 | 0,086 | 0,098 | 0,647 | 0,171 | 0,095 |
| Test | 0,453 | 0,037 | 0,034 | 0,444 | 0,063 | -0,021 |

Lecture : l'AUC vaut 1,0 à l'entraînement mais environ 0,5 en validation et au test. Le modèle de référence mémorise l'entraînement et ne généralise pas aux lots futurs. Avec 9 défauts, l'AUC de test (0,453) n'est pas statistiquement distinguable du hasard. Ce comportement est fréquemment rapporté sur SECOM : jeu très bruité, 590 capteurs pour 104 défauts, procédé susceptible de dériver dans le temps.

**Configuration actuelle** : sélection de 40 capteurs parmi les 444 conservés après filtrage, espace de recherche régularisé, 185 arbres, intervalles bootstrap. La recherche d'hyperparamètres dure environ 5 minutes, contre environ 12 minutes sans sélection (exécution sur Google Colab).

| Jeu | ROC AUC [IC 95 %] | PR AUC [IC 95 %] | Précision | Rappel | F1 | MCC |
|---|---|---|---|---|---|---|
| Entraînement | 0,997 | 0,947 | 0,119 | 1,000 | 0,213 | 0,228 |
| Validation | 0,549 [0,422 ; 0,675] | 0,086 [0,052 ; 0,166] | 0,095 | 0,529 | 0,161 | 0,071 |
| Test | 0,483 [0,381 ; 0,586] | 0,038 [0,020 ; 0,073] | 0,028 | 0,333 | 0,051 | -0,051 |

Lecture :

- Les intervalles de confiance de l'AUC contiennent 0,5 en validation comme au test : le modèle n'est pas distinguable du hasard.
- La précision moyenne (PR AUC) est égale au taux de défauts (7,2 % en validation, 3,8 % au test), ce qui correspond à un classifieur aléatoire.
- La précision (0,095 en validation, 0,028 au test) est du même ordre que le taux de défauts : environ 9 alertes sur 10 sont de fausses alertes en validation, et davantage au test.
- Par rapport à la première exécution, les écarts d'AUC (0,521 vers 0,549 en validation, 0,453 vers 0,483 au test) sont très inférieurs à la largeur des intervalles : la sélection de capteurs et la régularisation n'ont pas produit d'amélioration démontrable.
- Le surapprentissage persiste : l'AUC d'entraînement reste proche de 1 (0,997) malgré seulement 40 capteurs.
- Les expériences de diagnostic de la section 6.7 (découpage aléatoire, sans sélection) ne sont pas encore documentées ici.

Pour conclure qu'un modèle apporte une information réelle, la borne basse de l'intervalle de l'AUC doit rester au-dessus de 0,5. Les intervalles reflètent uniquement l'incertitude liée à la taille du jeu évalué, pas la variabilité due à l'entraînement du modèle. Les valeurs exactes dépendent de la version des bibliothèques et du découpage (voir section 10).

### Comparaison des modèles (évaluation chronologique glissante)

Résultats de `python scripts/compare_models.py` : 5 blocs de test successifs (40 % des lots les plus anciens pour le premier entraînement), prédictions hors période regroupées, hyperparamètres par défaut, exécution sur Google Colab.

| Modèle | ROC AUC groupée [IC 95 %] | PR AUC groupée [IC 95 %] | AUC moyenne par pli (écart-type) | Signal détecté |
|---|---|---|---|---|
| xgboost | 0,642 [0,567 ; 0,722] | 0,080 [0,048 ; 0,172] | 0,665 (0,101) | oui |
| random_forest | 0,615 [0,520 ; 0,704] | 0,095 [0,050 ; 0,203] | 0,664 (0,150) | oui |
| extra_trees | 0,554 [0,450 ; 0,646] | 0,081 [0,043 ; 0,182] | 0,572 (0,215) | non |
| logistic_regression | 0,494 [0,416 ; 0,576] | 0,043 [0,029 ; 0,071] | 0,537 (0,155) | non |

Les blocs de test contiennent 39 défauts sur 940 lots (taux de 4,1 %), contre 65 défauts sur 627 lots (environ 10 %) dans la fenêtre initiale d'entraînement.

Lecture :

- XGBoost est le seul modèle dont l'intervalle de l'AUC exclut nettement 0,5. L'AUC de 0,64 est modeste mais indique un signal faible, cohérent avec les valeurs rapportées dans la littérature pour une évaluation chronologique. Sa précision moyenne (0,080) vaut environ deux fois le taux de défauts (0,041).
- La forêt aléatoire obtient un résultat proche (AUC 0,615), avec une borne basse à peine au-dessus de 0,5. La différence avec XGBoost est inférieure à la largeur des intervalles : les deux modèles ne peuvent pas être départagés.
- Les extra trees et la régression logistique ne détectent aucun signal. La précision moyenne de la régression logistique (0,043) est celle du hasard.
- Les résultats varient beaucoup d'un bloc à l'autre (écart-type de l'AUC par pli de 0,10 à 0,22) : le modèle n'est pas fiable bloc par bloc.
- Le taux de défauts passe d'environ 10 % à 4 % au fil du temps : le procédé n'est pas stationnaire, ce qui explique en partie la difficulté.
- Précautions : hyperparamètres par défaut (non optimisés), intervalles optimistes car les lots consécutifs sont corrélés, et choix du meilleur de quatre modèles sur les mêmes données, ce qui biaise légèrement son score vers le haut.

### Expériences d'amélioration

À compléter après exécution de `python scripts/run_experiments.py`, à partir de `reports/experiments/experiments_summary.md` (variantes du pipeline et modèles, évaluation chronologique glissante).

| Expérience | Modèle | ROC AUC groupée [IC 95 %] | PR AUC groupée | AUC par pli : moyenne (écart-type) | Signal |
|---|---|---|---|---|---|
| à compléter | à compléter | à compléter | à compléter | à compléter | à compléter |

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

- **Peu de défauts** : 104 au total. Avec un découpage 70 / 15 / 15, la validation et le test en contiennent seulement 17 et 9 : le choix du seuil est bruité et les métriques de test sont très imprécises, comme le montrent les intervalles bootstrap.
- **Dérive temporelle** : le découpage chronologique, seul réaliste, est aussi le plus sévère. Les performances obtenues avec un découpage aléatoire (`secom_stratified.yaml`) ne sont pas représentatives de la production.
- **Intervalles bootstrap optimistes pour la comparaison de modèles** : les lots consécutifs sont corrélés, alors que le bootstrap les traite comme indépendants.
- **Pas de réentraînement final** sur entraînement et validation réunis, afin de conserver un jeu de validation propre pour l'arrêt anticipé et le seuil.
- **Variables anonymisées** : l'importance des capteurs ne peut pas être reliée à des étapes physiques du procédé sans connaissance du domaine.
- **Probabilités non calibrées** : `scale_pos_weight` décale les probabilités ; seul leur classement et le seuil retenu ont un sens opérationnel.

Pistes d'amélioration :

- recherche d'hyperparamètres du meilleur modèle à l'intérieur de l'évaluation glissante (validation croisée imbriquée) ;
- bootstrap par blocs pour tenir compte de l'autocorrélation temporelle des lots ;
- pondération des lots récents lors de l'entraînement, pour s'adapter à la dérive du procédé ;
- normalisation glissante des capteurs plutôt que simple retrait des capteurs qui dérivent ;
- recherche du nombre optimal de capteurs sélectionnés (`top_k`) dans la validation croisée ;
- explications locales avec SHAP ;
- recherche bayésienne d'hyperparamètres (Optuna) ;
- seuil basé sur un coût métier explicite (coût d'un défaut non détecté contre coût d'une fausse alarme) ;
- calibration des probabilités (régression isotonique ou de Platt) ;
- surveillance de la dérive des données en production ;
- exposition du modèle via une API de scoring.

## 11. Reproductibilité et qualité du code

- Graine aléatoire unique définie dans la configuration ; les versions des bibliothèques sont enregistrées avec chaque modèle.
- Préprocessing, filtrage et sélection de capteurs ajustés uniquement sur l'entraînement, y compris à l'intérieur de la validation croisée (le sélecteur fait partie du pipeline scikit-learn et est recalculé dans chaque pli).
- Découpage chronologique avec conservation des indices d'origine, ce qui permet de relier chaque prédiction à sa ligne source.
- Validation de la configuration au chargement, messages d'erreur explicites (colonnes manquantes, jeu de données trop petit, classe unique dans un sous-ensemble).
- Suite de tests pytest couvrant le chargement, le découpage, le préprocessing et la sélection de capteurs, le seuil, les métriques, les intervalles bootstrap, l'évaluation chronologique glissante, le filtre de dérive, tous les types de modèles (dont l'ensemble) et le pipeline complet.
- Sécurité : le format `joblib` repose sur `pickle`. Ne charger que des modèles de source fiable ; le fichier `xgb_model.json` est le format d'échange sûr.

## 12. Licence et références

Code distribué sous licence MIT (voir `LICENSE`).

Jeu de données : McCann, M. et Johnston, A. (2008). *SECOM* [jeu de données]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 (licence CC BY 4.0).

Algorithme : Chen, T. et Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
