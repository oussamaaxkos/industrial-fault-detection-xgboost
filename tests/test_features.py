from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faultdet.features import ColumnFilter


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
