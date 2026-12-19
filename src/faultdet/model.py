"""XGBoost model construction, tuning, thresholding and persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from faultdet.features import build_preprocessor
from faultdet.utils import get_logger, to_builtin

logger = get_logger(__name__)

EARLY_STOPPING_METRICS = ("logloss", "auc", "aucpr")

# Search space explored by the randomised search. The `clf__` prefix targets the
# classifier step of the preprocessing + model pipeline.
#
# The space is deliberately biased towards simple, strongly regularised models (shallow
# trees, large minimum child weight, aggressive subsampling, strong L2 penalty): with a few
# dozen faults, complex models memorise the training set and do not generalise.
SEARCH_SPACE: dict[str, Any] = {
    "clf__n_estimators": randint(100, 400),
    "clf__learning_rate": loguniform(0.01, 0.1),
    "clf__max_depth": randint(2, 5),
    "clf__min_child_weight": randint(3, 20),
    "clf__subsample": uniform(0.5, 0.4),
    "clf__colsample_bytree": uniform(0.3, 0.5),
    "clf__gamma": uniform(0.0, 5.0),
    "clf__reg_alpha": loguniform(1e-2, 10.0),
    "clf__reg_lambda": loguniform(1.0, 50.0),
}


def compute_scale_pos_weight(y: pd.Series) -> float:
    """Ratio of negative to positive samples, the usual XGBoost imbalance correction."""
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0:
        raise ValueError("The training set contains no positive sample.")
    return negatives / positives


def build_classifier(
    params: dict[str, Any],
    *,
    n_estimators: int,
    early_stopping_rounds: int | None = None,
    scale_pos_weight: float = 1.0,
    early_stopping_metric: str = "logloss",
    seed: int = 42,
    n_jobs: int = -1,
) -> XGBClassifier:
    """Create an XGBoost classifier for binary fault detection.

    All metrics in EARLY_STOPPING_METRICS are recorded during training. When early
    stopping is enabled, XGBoost monitors the last metric of the list on the last
    evaluation set, i.e. `early_stopping_metric` on the validation set.

    The default is the logloss: rank metrics such as AUC or AUC-PR depend on a handful
    of positive samples when the validation set is small and the faults are rare, which
    makes the selected number of trees very unstable.
    """
    if early_stopping_metric not in EARLY_STOPPING_METRICS:
        raise ValueError(f"early_stopping_metric must be one of {EARLY_STOPPING_METRICS}.")
    eval_metric = [m for m in EARLY_STOPPING_METRICS if m != early_stopping_metric]
    eval_metric.append(early_stopping_metric)

    return XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        n_estimators=n_estimators,
        scale_pos_weight=scale_pos_weight,
        eval_metric=eval_metric,
        early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
        n_jobs=n_jobs,
        **params,
    )


def tune_hyperparameters(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    preprocessing_cfg: dict[str, Any],
    base_params: dict[str, Any],
    tuning_cfg: dict[str, Any],
    scale_pos_weight: float,
    temporal: bool,
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Randomised hyperparameter search with leakage-free cross-validation.

    The preprocessing (column filter and optional feature selection) is part of the
    pipeline, so it is refitted inside every fold and never sees the validation fold.
    Folds respect the chronology (expanding window) when the split is temporal.
    """
    params = {k: v for k, v in base_params.items() if k != "n_estimators"}
    pipeline = Pipeline(
        [
            ("prep", build_preprocessor(preprocessing_cfg, seed=seed, n_jobs=n_jobs)),
            (
                "clf",
                build_classifier(
                    params,
                    n_estimators=300,
                    scale_pos_weight=scale_pos_weight,
                    seed=seed,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )

    n_splits = int(tuning_cfg["cv_splits"])
    if temporal:
        cv = TimeSeriesSplit(n_splits=n_splits)
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=SEARCH_SPACE,
        n_iter=int(tuning_cfg["n_iter"]),
        scoring=tuning_cfg["scoring"],
        cv=cv,
        random_state=seed,
        refit=False,
        n_jobs=1,  # XGBoost already parallelises internally
        error_score="raise",
    )
    logger.info(
        "Hyperparameter search: %d candidates x %d folds (scoring=%s, %s CV)",
        search.n_iter,
        n_splits,
        tuning_cfg["scoring"],
        "temporal" if temporal else "stratified",
    )
    search.fit(X, y)

    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")

    def strip(params_dict: dict[str, Any]) -> dict[str, Any]:
        return {k.split("__", 1)[1]: to_builtin(v) for k, v in params_dict.items()}

    best = results.iloc[0]
    top = [
        {
            "rank": int(row["rank_test_score"]),
            "mean_score": float(row["mean_test_score"]),
            "std_score": float(row["std_test_score"]),
            "params": strip(row["params"]),
        }
        for _, row in results.head(5).iterrows()
    ]
    logger.info("Best CV %s: %.4f", tuning_cfg["scoring"], float(best["mean_test_score"]))
    return {
        "best_params": strip(best["params"]),
        "best_score": float(best["mean_test_score"]),
        "scoring": tuning_cfg["scoring"],
        "top_candidates": top,
    }


def fit_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    preprocessing_cfg: dict[str, Any],
    params: dict[str, Any],
    n_estimators: int,
    early_stopping_rounds: int,
    scale_pos_weight: float,
    seed: int,
    n_jobs: int,
    early_stopping_metric: str = "logloss",
) -> tuple[Pipeline, XGBClassifier]:
    """Fit the preprocessing and the classifier, with early stopping on the validation set.

    The preprocessing (column filter, optional feature selection) is fitted on the training
    data only; the validation set is merely transformed.
    """
    preprocessor = build_preprocessor(preprocessing_cfg, seed=seed, n_jobs=n_jobs)
    preprocessor.fit(X_train, y_train)
    Xtr = preprocessor.transform(X_train)
    Xva = preprocessor.transform(X_val)

    classifier = build_classifier(
        {k: v for k, v in params.items() if k != "n_estimators"},
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        scale_pos_weight=scale_pos_weight,
        early_stopping_metric=early_stopping_metric,
        seed=seed,
        n_jobs=n_jobs,
    )
    classifier.fit(Xtr, y_train, eval_set=[(Xtr, y_train), (Xva, y_val)], verbose=False)
    logger.info(
        "Model fitted on %d features; best iteration: %s",
        Xtr.shape[1],
        getattr(classifier, "best_iteration", "n/a"),
    )
    return preprocessor, classifier


def select_threshold(y_true: Any, proba: Any, beta: float = 1.0) -> tuple[float, float]:
    """Return the probability threshold maximising the F-beta score, and that score."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    beta_sq = beta**2
    denominator = beta_sq * precision + recall
    fbeta = np.divide(
        (1.0 + beta_sq) * precision * recall,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator > 0,
    )
    best = int(np.argmax(fbeta))
    return float(thresholds[best]), float(fbeta[best])


@dataclass
class ModelBundle:
    """Everything required to score new data: preprocessing, model and decision threshold."""

    preprocessor: Pipeline
    model: XGBClassifier
    threshold: float
    feature_names_in: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        absent = [c for c in self.feature_names_in if c not in X.columns]
        if absent:
            raise ValueError(f"Input is missing {len(absent)} expected column(s): {absent[:10]}")
        return self.preprocessor.transform(X[self.feature_names_in])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of fault for each row."""
        return self.model.predict_proba(self._prepare(X))[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Binary fault prediction using the stored (or a custom) threshold."""
        cutoff = self.threshold if threshold is None else threshold
        return (self.predict_proba(X) >= cutoff).astype(int)

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """Importance of every retained feature, sorted in decreasing order."""
        scores = self.model.get_booster().get_score(importance_type=importance_type)
        used = list(self.model.feature_names_in_)
        series = pd.Series(scores, dtype=float).reindex(used)
        return series.fillna(0.0).sort_values(ascending=False).rename(importance_type)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> ModelBundle:
        """Load a bundle. Only load files from trusted sources (joblib relies on pickle)."""
        bundle = joblib.load(path)
        if not isinstance(bundle, ModelBundle):
            raise TypeError(f"{path} does not contain a ModelBundle.")
        return bundle
