from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faultdet.backtest import (
    backtest_model,
    chronological_order,
    format_experiments_table,
    format_markdown_table,
    make_backtest_folds,
    run_backtest,
    run_experiments,
    write_comparison,
    write_experiments,
)
from faultdet.data import Dataset


def test_folds_are_chronological_expanding_and_disjoint():
    folds = make_backtest_folds(1000, n_folds=5, initial_fraction=0.4)

    assert len(folds) == 5
    previous_end = 400
    for train, test in folds:
        assert train[0] == 0 and train[-1] + 1 == test[0]  # train = everything before test
        assert test[0] == previous_end  # test blocks follow each other without overlap
        previous_end = test[-1] + 1
    assert previous_end == 1000  # the last block reaches the end of the data
    assert [len(train) for train, _ in folds] == sorted(len(train) for train, _ in folds)


def test_fold_validation():
    with pytest.raises(ValueError):
        make_backtest_folds(100, n_folds=0, initial_fraction=0.4)
    with pytest.raises(ValueError):
        make_backtest_folds(100, n_folds=5, initial_fraction=1.5)
    with pytest.raises(ValueError, match="too small"):
        make_backtest_folds(10, n_folds=20, initial_fraction=0.4)


def test_chronological_order_sorts_by_timestamp():
    stamps = pd.Series(pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]))
    dataset = Dataset(X=pd.DataFrame({"a": [3, 1, 2]}), y=pd.Series([0, 1, 0]), timestamps=stamps)
    assert list(chronological_order(dataset)) == [1, 2, 0]

    no_time = Dataset(X=pd.DataFrame({"a": [3, 1, 2]}), y=pd.Series([0, 1, 0]))
    assert list(chronological_order(no_time)) == [0, 1, 2]


def test_backtest_model_pools_all_out_of_time_predictions(test_config, synthetic_df):
    X = synthetic_df.drop(columns=["target", "timestamp"])
    y = synthetic_df["target"]
    folds = make_backtest_folds(len(X), n_folds=3, initial_fraction=0.4)

    result = backtest_model("xgboost", X, y, folds, test_config)
    summary = result["summary"]

    assert summary["n_samples"] == sum(len(test) for _, test in folds)
    assert summary["n_faults"] == int(y.iloc[folds[0][1][0] :].sum())
    assert len(result["folds"]) == 3
    assert summary["pooled_roc_auc"] > 0.6
    assert summary["pooled_roc_auc_lower"] <= summary["pooled_roc_auc"] <= (
        summary["pooled_roc_auc_upper"]
    )
    assert summary["signal_detected"] is True


def test_run_backtest_ranks_models_and_writes_outputs(test_config, tmp_path):
    models = ["xgboost", "random_forest", "logistic_regression"]
    result = run_backtest(test_config, model_types=models)

    ranking = [s["model"] for s in result["summary"]]
    assert set(ranking) == {"xgboost", "random_forest", "logistic_regression"}
    aucs = [s["pooled_roc_auc"] for s in result["summary"]]
    assert aucs == sorted(aucs, reverse=True)
    assert len(result["folds"]) == 3 * 3

    table = format_markdown_table(result)
    assert table.count("\n| ") >= 3 and "Signal détecté" in table

    directory = write_comparison(result, tmp_path / "comparison")
    expected = (
        "backtest.json",
        "backtest_summary.csv",
        "backtest_folds.csv",
        "backtest_summary.md",
    )
    for name in expected:
        assert (directory / name).exists(), name
    summary = pd.read_csv(directory / "backtest_summary.csv")
    assert list(summary["model"]) == ranking


def test_backtest_detects_no_signal_in_pure_noise(test_config, tmp_path):
    rng = np.random.default_rng(0)
    n = 900
    frame = pd.DataFrame(rng.normal(size=(n, 15)), columns=[f"s{i}" for i in range(15)])
    frame["target"] = (rng.random(n) < 0.08).astype(int)
    frame["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="h")
    path = tmp_path / "noise.csv"
    frame.to_csv(path, index=False)
    test_config["data"]["custom"]["path"] = str(path)

    result = run_backtest(test_config, model_types=["logistic_regression"])
    summary = result["summary"][0]

    assert summary["pooled_roc_auc_lower"] < 0.5 < summary["pooled_roc_auc_upper"]
    assert summary["signal_detected"] is False


def test_backtest_supports_the_ensemble(test_config):
    result = run_backtest(test_config, model_types=["ensemble"])
    summary = result["summary"][0]
    assert summary["model"] == "ensemble"
    assert summary["pooled_roc_auc"] > 0.6


def test_run_experiments_gathers_and_ranks_the_variants(test_config, tmp_path):
    import copy

    variant = copy.deepcopy(test_config)
    variant["preprocessing"]["feature_selection"] = {"enabled": True, "top_k": 8}
    drift = copy.deepcopy(test_config)
    drift["preprocessing"]["drift_filter"] = {"enabled": True, "max_ks": 0.3, "max_drop_ratio": 0.5}

    result = run_experiments(
        [("base", test_config), ("top8", variant), ("drift", drift)],
        model_types=["xgboost", "random_forest"],
    )

    assert result["n_experiments"] == 3
    assert len(result["rows"]) == 6
    assert {r["experiment"] for r in result["rows"]} == {"base", "top8", "drift"}
    aucs = [r["pooled_roc_auc"] for r in result["rows"]]
    assert aucs == sorted(aucs, reverse=True)

    table = format_experiments_table(result)
    assert "| top8 |" in table and "variantes" in table

    directory = write_experiments(result, tmp_path / "experiments")
    for name in ("experiments.json", "experiments_summary.csv", "experiments_summary.md"):
        assert (directory / name).exists(), name


def test_run_experiments_requires_a_configuration():
    with pytest.raises(ValueError):
        run_experiments([])
