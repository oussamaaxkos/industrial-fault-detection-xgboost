from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faultdet.features import ColumnFilter, FeatureSelector, build_preprocessor


@pytest.fixture()
def frame():
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame(
        {
            "good": rng.normal(size=n),
            "constant": np.ones(n),
            "mostly_missing": np.where(rng.random(n) < 0.8, np.nan, 1.0),
            "also_good": rng.normal(size=n),
            "partly_missing": np.where(rng.random(n) < 0.2, np.nan, rng.normal(size=n)),
        }
    )
    return df


def test_filter_drops_constant_and_sparse_columns(frame):
    flt = ColumnFilter(max_missing_ratio=0.5, drop_constant=True).fit(frame)

    assert flt.columns_out_ == ["good", "also_good", "partly_missing"]
    assert flt.dropped_missing_ == ["mostly_missing"]
    assert flt.dropped_constant_ == ["constant"]
    assert list(flt.transform(frame).columns) == flt.columns_out_


def test_filter_keeps_missing_values_untouched(frame):
    transformed = ColumnFilter().fit_transform(frame)
    assert transformed["partly_missing"].isna().sum() == frame["partly_missing"].isna().sum()


def test_filter_can_keep_constant_columns(frame):
    flt = ColumnFilter(drop_constant=False).fit(frame)
    assert "constant" in flt.columns_out_


def test_filter_statistics_come_from_fit_only(frame):
    flt = ColumnFilter().fit(frame)
    other = frame.copy()
    other["good"] = np.nan  # would be dropped if statistics were recomputed
    assert "good" in flt.transform(other).columns


def test_transform_reports_missing_columns(frame):
    flt = ColumnFilter().fit(frame)
    with pytest.raises(ValueError, match="missing"):
        flt.transform(frame.drop(columns=["good"]))


def test_filter_raises_when_nothing_is_left():
    df = pd.DataFrame({"a": [1.0, 1.0], "b": [2.0, 2.0]})
    with pytest.raises(ValueError, match="every column"):
        ColumnFilter().fit(df)


# --------------------------------------------------------------------------- #
# FeatureSelector and preprocessing pipeline
# --------------------------------------------------------------------------- #
@pytest.fixture()
def signal_frame():
    """Two informative sensors among 20 noisy ones, with 10 % of faults."""
    rng = np.random.default_rng(1)
    n = 600
    y = (rng.random(n) < 0.1).astype(int)
    X = pd.DataFrame(rng.normal(size=(n, 20)), columns=[f"s{i:02d}" for i in range(20)])
    X["s03"] += 3.0 * y
    X["s11"] -= 2.5 * y
    return X, pd.Series(y)


def test_selector_keeps_the_informative_columns(signal_frame):
    X, y = signal_frame
    selector = FeatureSelector(top_k=5, random_state=0, n_jobs=1).fit(X, y)

    assert len(selector.columns_out_) <= 5
    assert {"s03", "s11"} <= set(selector.columns_out_)
    # original column order is preserved
    assert selector.columns_out_ == [c for c in X.columns if c in selector.columns_out_]
    assert list(selector.transform(X).columns) == selector.columns_out_


def test_selector_ranking_comes_from_fit_only(signal_frame):
    X, y = signal_frame
    selector = FeatureSelector(top_k=3, random_state=0, n_jobs=1).fit(X, y)

    other = X.copy()
    other["s03"] = 0.0  # changing the data afterwards must not change the selection
    assert list(selector.transform(other).columns) == selector.columns_out_


def test_selector_requires_a_target(signal_frame):
    X, _ = signal_frame
    with pytest.raises(ValueError, match="target"):
        FeatureSelector().fit(X, None)


def test_selector_top_k_larger_than_number_of_columns(signal_frame):
    X, y = signal_frame
    selector = FeatureSelector(top_k=500, random_state=0, n_jobs=1).fit(X, y)
    assert 2 <= len(selector.columns_out_) <= X.shape[1]


def test_selector_transform_reports_missing_columns(signal_frame):
    X, y = signal_frame
    selector = FeatureSelector(top_k=5, random_state=0, n_jobs=1).fit(X, y)
    with pytest.raises(ValueError, match="missing"):
        selector.transform(X.drop(columns=selector.columns_out_[:1]))


def test_build_preprocessor_steps_follow_the_config(signal_frame):
    X, y = signal_frame
    base = {"max_missing_ratio": 0.5, "drop_constant": True}

    plain = build_preprocessor(base)
    assert [name for name, _ in plain.steps] == ["filter"]

    cfg = {**base, "feature_selection": {"enabled": True, "top_k": 4}}
    full = build_preprocessor(cfg, seed=0, n_jobs=1).fit(X, y)
    assert [name for name, _ in full.steps] == ["filter", "select"]
    assert full.transform(X).shape[1] <= 4
