"""Feature selection transformers fitted on the training data only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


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
        X = self._as_frame(X)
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
        X = self._as_frame(X)
        absent = [c for c in self.columns_out_ if c not in X.columns]
        if absent:
            raise ValueError(f"Input is missing {len(absent)} expected column(s): {absent[:10]}")
        return X.loc[:, self.columns_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "columns_out_")
        return np.asarray(self.columns_out_, dtype=object)

    def _as_frame(self, X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X, columns=getattr(self, "columns_in_", None))


def build_column_filter(preprocessing_cfg: dict[str, Any]) -> ColumnFilter:
    """Create a ColumnFilter from the `preprocessing` section of the configuration."""
    return ColumnFilter(
        max_missing_ratio=preprocessing_cfg["max_missing_ratio"],
        drop_constant=preprocessing_cfg["drop_constant"],
    )
