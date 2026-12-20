"""Feature filtering and selection transformers, always fitted on the training data only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from faultdet.utils import get_logger

logger = get_logger(__name__)


def _as_frame(X: Any, columns: Any = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(X, columns=columns)


class ColumnFilter(BaseEstimator, TransformerMixin):
    """Remove uninformative columns.

    A column is dropped when its share of missing values exceeds `max_missing_ratio`
    or, if `drop_constant` is set, when it holds a single distinct value. Missing values
    of the remaining columns are left untouched because XGBoost handles them natively
    by learning a default split direction.

    The statistics are computed in `fit` only, so that no information from validation
    or test data leaks into the preprocessing.
    """

    def __init__(self, max_missing_ratio: float = 0.5, drop_constant: bool = True):
        self.max_missing_ratio = max_missing_ratio
        self.drop_constant = drop_constant

    def fit(self, X: pd.DataFrame, y: Any = None) -> ColumnFilter:
        X = _as_frame(X, getattr(self, "columns_in_", None))
        missing_ratio = X.isna().mean()
        keep = missing_ratio <= self.max_missing_ratio
        dropped_missing = list(X.columns[~keep.to_numpy()])

        dropped_constant: list[str] = []
        if self.drop_constant:
            constant = X.nunique(dropna=True) <= 1
            dropped_constant = list(X.columns[(constant & keep).to_numpy()])
            keep = keep & ~constant

        columns_out = list(X.columns[keep.to_numpy()])
        if not columns_out:
            raise ValueError("ColumnFilter removed every column; relax the filtering thresholds.")

        self.columns_in_ = list(X.columns)
        self.columns_out_ = columns_out
        self.dropped_missing_ = dropped_missing
        self.dropped_constant_ = dropped_constant
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_out_")
        X = _as_frame(X, self.columns_in_)
        absent = [c for c in self.columns_out_ if c not in X.columns]
        if absent:
            raise ValueError(f"Input is missing {len(absent)} expected column(s): {absent[:10]}")
        return X.loc[:, self.columns_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "columns_out_")
        return np.asarray(self.columns_out_, dtype=object)


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Keep the `top_k` most informative columns according to XGBoost gain importance.

    With a few dozen faults and several hundred sensors, a boosted model readily memorises
    noise. A small, shallow and strongly subsampled XGBoost model is fitted on the training
    data to rank the sensors; only the best ones are passed to the final model. The class
    imbalance is handled internally with `scale_pos_weight`.

    The ranking is computed in `fit` only. Inside a cross-validation the selector is part of
    the scikit-learn pipeline, so it is refitted on every training fold and the validation
    fold never influences the selection.
    """

    def __init__(
        self,
        top_k: int = 40,
        n_estimators: int = 150,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.top_k = top_k
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y: Any) -> FeatureSelector:
        if y is None:
            raise ValueError("FeatureSelector requires the target to rank the features.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")

        X = _as_frame(X, getattr(self, "columns_in_", None))
        y = np.asarray(y).astype(int)
        positives = int(y.sum())
        scale_pos_weight = (len(y) - positives) / positives if positives else 1.0

        ranker = XGBClassifier(
            objective="binary:logistic",
            tree_method="hist",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=2,
            scale_pos_weight=scale_pos_weight,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        ranker.fit(X, y)

        gain = ranker.get_booster().get_score(importance_type="gain")
        scores = pd.Series(gain, dtype=float).reindex(X.columns).fillna(0.0)
        k = min(int(self.top_k), X.shape[1])

        if (scores > 0).sum() == 0:
            logger.warning("No feature received any split; keeping the first %d columns.", k)
            selected = list(X.columns[:k])
        else:
            ranked = scores.sort_values(ascending=False, kind="stable")
            best = set(ranked.head(k).index[ranked.head(k) > 0])
            selected = [c for c in X.columns if c in best]  # keep the original column order

        self.columns_in_ = list(X.columns)
        self.columns_out_ = selected
        self.scores_ = scores.sort_values(ascending=False, kind="stable")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_out_")
        X = _as_frame(X, self.columns_in_)
        absent = [c for c in self.columns_out_ if c not in X.columns]
        if absent:
            raise ValueError(f"Input is missing {len(absent)} expected column(s): {absent[:10]}")
        return X.loc[:, self.columns_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "columns_out_")
        return np.asarray(self.columns_out_, dtype=object)


class DriftFilter(BaseEstimator, TransformerMixin):
    """Remove the sensors whose distribution changes over time.

    The training rows, assumed to be in chronological order, are cut in two halves (older and
    more recent). For every sensor, the drift score is the largest of two quantities: the
    Kolmogorov-Smirnov statistic between the two halves (0 = identical distributions, 1 =
    disjoint) and the change in the share of missing values. Sensors whose score exceeds
    `max_ks` are removed, most drifting first, without ever removing more than
    `max_drop_ratio` of the columns.

    The idea is that a sensor whose behaviour changes between the past and the recent period
    gives relations learned on the past that do not hold on the future. The statistics are
    computed in `fit` only. With a random (non chronological) split, the two halves are
    interchangeable and almost nothing is removed.
    """

    def __init__(self, max_ks: float = 0.3, max_drop_ratio: float = 0.5, min_values: int = 20):
        self.max_ks = max_ks
        self.max_drop_ratio = max_drop_ratio
        self.min_values = min_values

    def fit(self, X: pd.DataFrame, y: Any = None) -> DriftFilter:
        X = _as_frame(X, getattr(self, "columns_in_", None))
        n_rows = len(X)
        columns = list(X.columns)
        scores = pd.Series(0.0, index=columns)

        if n_rows >= 2 * self.min_values:
            half = n_rows // 2
            early, late = X.iloc[:half], X.iloc[half:]
            missing_shift = (early.isna().mean() - late.isna().mean()).abs()
            for column in columns:
                a = early[column].dropna().to_numpy()
                b = late[column].dropna().to_numpy()
                ks = 0.0
                if len(a) >= self.min_values and len(b) >= self.min_values:
                    ks = float(ks_2samp(a, b).statistic)
                scores[column] = max(ks, float(missing_shift[column]))
        else:
            logger.warning("Too few rows (%d) to measure the drift; no sensor removed.", n_rows)

        ranked = scores.sort_values(ascending=False, kind="stable")
        drifting = ranked[ranked > self.max_ks]
        max_drop = int(np.floor(self.max_drop_ratio * len(columns)))
        dropped = set(drifting.index[:max_drop])
        if len(drifting) > max_drop:
            logger.warning(
                "%d sensors exceed the drift threshold; only the %d most drifting are removed.",
                len(drifting),
                max_drop,
            )

        self.columns_in_ = columns
        self.columns_out_ = [c for c in columns if c not in dropped]
        self.dropped_ = [c for c in ranked.index if c in dropped]
        self.scores_ = ranked
        logger.info(
            "Drift filter: %d of %d sensors removed (max drift score %.3f, threshold %.2f)",
            len(dropped),
            len(columns),
            float(ranked.iloc[0]) if len(ranked) else 0.0,
            self.max_ks,
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_out_")
        X = _as_frame(X, self.columns_in_)
        absent = [c for c in self.columns_out_ if c not in X.columns]
        if absent:
            raise ValueError(f"Input is missing {len(absent)} expected column(s): {absent[:10]}")
        return X.loc[:, self.columns_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "columns_out_")
        return np.asarray(self.columns_out_, dtype=object)


def build_column_filter(preprocessing_cfg: dict[str, Any]) -> ColumnFilter:
    """Create a ColumnFilter from the `preprocessing` section of the configuration."""
    return ColumnFilter(
        max_missing_ratio=preprocessing_cfg["max_missing_ratio"],
        drop_constant=preprocessing_cfg["drop_constant"],
    )


def build_preprocessor(
    preprocessing_cfg: dict[str, Any],
    seed: int = 42,
    n_jobs: int = -1,
    model_type: str = "xgboost",
) -> Pipeline:
    """Create the preprocessing pipeline.

    Steps: `filter` (column filter), `drift` (optional removal of drifting sensors), `select`
    (optional feature selection) and, for the
    models that cannot handle missing values natively, `impute` (median) and, for the
    logistic regression, `scale` (standardisation). XGBoost needs neither: it learns a
    default direction for missing values and is insensitive to the scale of the features.

    All steps are fitted on the training data only and keep the pandas column names.
    """
    steps: list[tuple[str, Any]] = [("filter", build_column_filter(preprocessing_cfg))]
    drift = preprocessing_cfg.get("drift_filter") or {}
    if drift.get("enabled", False):
        steps.append(
            (
                "drift",
                DriftFilter(
                    max_ks=float(drift.get("max_ks", 0.3)),
                    max_drop_ratio=float(drift.get("max_drop_ratio", 0.5)),
                ),
            )
        )
    selection = preprocessing_cfg.get("feature_selection") or {}
    if selection.get("enabled", False):
        steps.append(
            (
                "select",
                FeatureSelector(top_k=int(selection["top_k"]), random_state=seed, n_jobs=n_jobs),
            )
        )
    if model_type != "xgboost":
        steps.append(("impute", SimpleImputer(strategy="median").set_output(transform="pandas")))
    if model_type == "logistic_regression":
        steps.append(("scale", StandardScaler().set_output(transform="pandas")))
    return Pipeline(steps)
