from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faultdet.data import (
    Dataset,
    load_custom_csv,
    load_secom,
    profile_dataset,
    split_dataset,
)


def _as_dataset(df: pd.DataFrame) -> Dataset:
    return Dataset(
        X=df.drop(columns=["target", "timestamp"]), y=df["target"], timestamps=df["timestamp"]
    )


def test_load_secom_parses_features_labels_and_timestamps(tmp_path):
    (tmp_path / "secom.data").write_text("1.0 2.0 NaN\n4.0 NaN 6.0\n7.0 8.0 9.0\n")
    (tmp_path / "secom_labels.data").write_text(
        '-1 "19/07/2008 11:55:00"\n1 "19/07/2008 12:32:00"\n-1 "19/07/2008 13:17:00"\n'
    )

    dataset = load_secom(tmp_path)

    assert dataset.X.shape == (3, 3)
    assert list(dataset.X.columns) == ["sensor_000", "sensor_001", "sensor_002"]
    assert int(dataset.X.isna().sum().sum()) == 2
    assert list(dataset.y) == [0, 1, 0]
    assert dataset.timestamps.is_monotonic_increasing
    assert dataset.timestamps.iloc[0] == pd.Timestamp("2008-07-19 11:55:00")


def test_load_secom_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_secom(tmp_path)


def test_load_secom_detects_row_mismatch(tmp_path):
    (tmp_path / "secom.data").write_text("1.0 2.0\n3.0 4.0\n")
    (tmp_path / "secom_labels.data").write_text('-1 "19/07/2008 11:55:00"\n')
    with pytest.raises(ValueError, match="mismatch"):
        load_secom(tmp_path)


def test_load_custom_csv_cleans_columns(tmp_path):
    df = pd.DataFrame(
        {
            "temp[C]": [1.0, 2.0, np.inf, 4.0],
            "pressure": [1, 2, 3, 4],
            "batch": ["a", "b", "c", "d"],
            "fault": ["no", "yes", "no", "yes"],
            "ts": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)

    dataset = load_custom_csv(path, target="fault", timestamp="ts", positive_label="yes")

    assert list(dataset.X.columns) == ["temp_C_", "pressure"]
    assert list(dataset.y) == [0, 1, 0, 1]
    assert np.isnan(dataset.X.loc[2, "temp_C_"])
    assert dataset.timestamps.iloc[0] == pd.Timestamp("2024-01-01")


def test_temporal_split_is_chronological(synthetic_df):
    shuffled = synthetic_df.sample(frac=1.0, random_state=1)
    dataset = _as_dataset(shuffled)

    splits = split_dataset(dataset, "temporal", val_size=0.15, test_size=0.15)

    ts = dataset.timestamps
    assert ts.loc[splits.train.X.index].max() <= ts.loc[splits.val.X.index].min()
    assert ts.loc[splits.val.X.index].max() <= ts.loc[splits.test.X.index].min()
    total = len(splits.train.y) + len(splits.val.y) + len(splits.test.y)
    assert total == len(synthetic_df)


def test_stratified_split_preserves_fault_rate(synthetic_df):
    dataset = _as_dataset(synthetic_df)
    splits = split_dataset(dataset, "stratified", val_size=0.15, test_size=0.15, seed=3)

    overall = dataset.y.mean()
    for _, part in splits.items():
        assert abs(part.y.mean() - overall) < 0.02


def test_split_rejects_single_class_subsets():
    n = 200
    y = np.zeros(n, dtype=int)
    y[:10] = 1  # faults only in the oldest rows
    dataset = Dataset(
        X=pd.DataFrame({"a": np.arange(n, dtype=float)}),
        y=pd.Series(y),
        timestamps=pd.Series(pd.date_range("2024-01-01", periods=n, freq="h")),
    )
    with pytest.raises(ValueError, match="single class"):
        split_dataset(dataset, "temporal", val_size=0.15, test_size=0.15)


def test_profile_dataset_counts(synthetic_df):
    profile = profile_dataset(_as_dataset(synthetic_df), max_missing_ratio=0.5)

    assert profile["n_samples"] == len(synthetic_df)
    assert profile["n_features"] == 30
    assert profile["n_constant_features"] >= 1
    assert profile["n_features_above_missing_threshold"] >= 1
    assert 0.06 < profile["fault_rate"] < 0.10
