"""Model construction (XGBoost and scikit-learn baselines), tuning, thresholding, persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from faultdet.features import build_preprocessor
from faultdet.utils import get_logger, to_builtin

logger = get_logger(__name__)

SUPPORTED_MODELS = ("xgboost", "logistic_regression", "random_forest", "extra_trees", "ensemble")
EARLY_STOPPING_METRICS = ("logloss", "auc", "aucpr")

# Search spaces explored by the randomised search. The `clf__` prefix targets the
# classifier step of the preprocessing + model pipeline.
#
# The spaces are deliberately biased towards simple, strongly regularised models (shallow
# trees, large leaves, strong penalties): with a few dozen faults, complex models memorise
# the training set and do not generalise.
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

_FOREST_SPACE: dict[str, Any] = {
    "clf__n_estimators": randint(200, 600),
    "clf__max_depth": randint(3, 10),
    "clf__min_samples_leaf": randint(3, 20),
    "clf__max_features": ["sqrt", "log2", 0.3],
}

SEARCH_SPACES: dict[str, dict[str, Any]] = {
    "xgboost": SEARCH_SPACE,
    "logistic_regression": {"clf__C": loguniform(1e-4, 1.0)},
    "random_forest": _FOREST_SPACE,
    "extra_trees": _FOREST_SPACE,
}


class SoftVotingEnsemble(BaseEstimator, ClassifierMixin):
    """Average of the fault probabilities predicted by several classifiers.

    Averaging models of different families reduces the variance of the predictions, which
    matters when the training set holds only a few dozen faults. XGBoost (with
    `scale_pos_weight`) and the balanced random forest both push their probabilities towards
    a balanced prior, so their scales are comparable and a plain mean is meaningful.
    """

    def __init__(self, members: list[tuple[str, Any]]):
        self.members = members

    def fit(self, X: pd.DataFrame, y: Any) -> SoftVotingEnsemble:
        for _, estimator in self.members:
            estimator.fit(X, y)
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        fault = np.mean([est.predict_proba(X)[:, 1] for _, est in self.members], axis=0)
        return np.column_stack([1.0 - fault, fault])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Mean of the member importances, each normalised to sum to one."""
        scores = []
        for _, est in self.members:
            values = np.asarray(est.feature_importances_, dtype=float)
            total = values.sum()
            scores.append(values / total if total > 0 else values)
        return np.mean(scores, axis=0)


def check_model_type(model_type: str) -> str:
    if model_type not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model type '{model_type}'. Supported: {SUPPORTED_MODELS}.")
    return model_type


def default_params(model_cfg: dict[str, Any], model_type: str) -> dict[str, Any]:
    """Default hyperparameters of a model type, read from the `model` config section.

    XGBoost parameters live in `model.params`; the other models are configured in
    `model.other_params.<type>`. The ensemble has no parameters of its own: it returns the
    parameters of its two members, `{"xgboost": {...}, "random_forest": {...}}`.
    """
    check_model_type(model_type)
    if model_type == "ensemble":
        return {
            "xgboost": default_params(model_cfg, "xgboost"),
            "random_forest": default_params(model_cfg, "random_forest"),
        }
    if model_type == "xgboost":
        return {k: v for k, v in (model_cfg.get("params") or {}).items() if k != "n_estimators"}
    return dict((model_cfg.get("other_params") or {}).get(model_type) or {})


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


def build_estimator(
    model_type: str,
    params: dict[str, Any],
    *,
    scale_pos_weight: float = 1.0,
    n_estimators: int = 300,
    early_stopping_rounds: int | None = None,
    early_stopping_metric: str = "logloss",
    seed: int = 42,
    n_jobs: int = -1,
) -> Any:
    """Create the classifier of a given type.

    The class imbalance is handled with `scale_pos_weight` for XGBoost and with balanced
    class weights for the scikit-learn models. `n_estimators` and the early stopping
    arguments only concern XGBoost (also the XGBoost member of the ensemble, which is trained
    with a fixed number of trees); the forests take their number of trees from `params`.
    """
    check_model_type(model_type)
    params = dict(params)

    if model_type == "ensemble":
        members = [
            (
                "xgboost",
                build_estimator(
                    "xgboost",
                    params.get("xgboost") or {},
                    scale_pos_weight=scale_pos_weight,
                    n_estimators=n_estimators,
                    seed=seed,
                    n_jobs=n_jobs,
                ),
            ),
            (
                "random_forest",
                build_estimator(
                    "random_forest", params.get("random_forest") or {}, seed=seed, n_jobs=n_jobs
                ),
            ),
        ]
        return SoftVotingEnsemble(members)

    if model_type == "xgboost":
        params.pop("n_estimators", None)
        return build_classifier(
            params,
            n_estimators=n_estimators,
            early_stopping_rounds=early_stopping_rounds,
            scale_pos_weight=scale_pos_weight,
            early_stopping_metric=early_stopping_metric,
            seed=seed,
            n_jobs=n_jobs,
        )

    if model_type == "logistic_regression":
        settings = {"C": 0.05, "max_iter": 2000, **params}
        return LogisticRegression(class_weight="balanced", random_state=seed, **settings)

    settings = {
        "n_estimators": 500,
        "max_depth": 6,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        **params,
    }
    forest = RandomForestClassifier if model_type == "random_forest" else ExtraTreesClassifier
    return forest(class_weight="balanced_subsample", random_state=seed, n_jobs=n_jobs, **settings)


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
    model_type: str = "xgboost",
) -> dict[str, Any]:
    """Randomised hyperparameter search with leakage-free cross-validation.

    The preprocessing (column filter, optional feature selection, imputation) is part of
    the pipeline, so it is refitted inside every fold and never sees the validation fold.
    Folds respect the chronology (expanding window) when the split is temporal.
    """
    check_model_type(model_type)
    if model_type not in SEARCH_SPACES:
        raise ValueError(f"Hyperparameter search is not available for '{model_type}'.")
    pipeline = Pipeline(
        [
            (
                "prep",
                build_preprocessor(
                    preprocessing_cfg, seed=seed, n_jobs=n_jobs, model_type=model_type
                ),
            ),
            (
                "clf",
                build_estimator(
                    model_type,
                    base_params,
                    scale_pos_weight=scale_pos_weight,
                    n_estimators=300,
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
        param_distributions=SEARCH_SPACES[model_type],
        n_iter=int(tuning_cfg["n_iter"]),
        scoring=tuning_cfg["scoring"],
        cv=cv,
        random_state=seed,
        refit=False,
        n_jobs=1,  # the estimators already parallelise internally
        error_score="raise",
    )
    logger.info(
        "Hyperparameter search (%s): %d candidates x %d folds (scoring=%s, %s CV)",
        model_type,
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
    model_type: str = "xgboost",
) -> tuple[Pipeline, Any]:
    """Fit the preprocessing and the classifier.

    XGBoost uses early stopping on the validation set. The scikit-learn models have no
    early stopping and are fitted on the training set only. The preprocessing is always
    fitted on the training data only; the validation set is merely transformed.
    """
    check_model_type(model_type)
    preprocessor = build_preprocessor(
        preprocessing_cfg, seed=seed, n_jobs=n_jobs, model_type=model_type
    )
    preprocessor.fit(X_train, y_train)
    Xtr = preprocessor.transform(X_train)

    classifier = build_estimator(
        model_type,
        params,
        scale_pos_weight=scale_pos_weight,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds if model_type == "xgboost" else None,
        early_stopping_metric=early_stopping_metric,
        seed=seed,
        n_jobs=n_jobs,
    )
    if model_type == "xgboost":
        Xva = preprocessor.transform(X_val)
        classifier.fit(Xtr, y_train, eval_set=[(Xtr, y_train), (Xva, y_val)], verbose=False)
    else:
        classifier.fit(Xtr, y_train)

    logger.info(
        "%s fitted on %d features; best iteration: %s",
        model_type,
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
    model: Any
    threshold: float
    feature_names_in: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    model_type: str = "xgboost"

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

    def importance_labels(self) -> tuple[str, str]:
        """Title and axis label describing the importance returned by `feature_importance`."""
        if self.model_type == "xgboost":
            return "Feature importance (gain)", "Average gain"
        if self.model_type == "logistic_regression":
            return "Feature importance (absolute coefficient)", "Absolute standardised coefficient"
        if self.model_type == "ensemble":
            return "Feature importance (mean of the members)", "Mean normalised importance"
        return "Feature importance (impurity decrease)", "Mean decrease in impurity"

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """Importance of every feature used by the model, sorted in decreasing order.

        XGBoost: average gain (or the given `importance_type`). Logistic regression: absolute
        value of the coefficients of the standardised features. Forests: impurity decrease.
        """
        used = list(self.model.feature_names_in_)
        if self.model_type == "xgboost":
            scores = self.model.get_booster().get_score(importance_type=importance_type)
            series = pd.Series(scores, dtype=float).reindex(used)
            name = importance_type
        elif self.model_type == "logistic_regression":
            series = pd.Series(np.abs(self.model.coef_.ravel()), index=used, dtype=float)
            name = "abs_coefficient"
        else:
            series = pd.Series(self.model.feature_importances_, index=used, dtype=float)
            name = "mean_normalised_importance" if self.model_type == "ensemble" else (
                "impurity_decrease"
            )
        return series.fillna(0.0).sort_values(ascending=False).rename(name)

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
