from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from faultdet.model import ModelBundle
from faultdet.pipeline import run_evaluation, run_training


def test_training_produces_artifacts_and_reasonable_metrics(test_config, tmp_path):
    result = run_training(test_config)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    assert (models_dir / "model.joblib").exists()
    assert (models_dir / "xgb_model.json").exists()
    for name in (
        "metrics.json",
        "run_summary.json",
        "data_profile.json",
        "feature_importance.csv",
        "predictions_test.csv",
    ):
        assert (reports_dir / name).exists(), name
    for figure in (
        "roc_curve_test.png",
        "precision_recall_curve_test.png",
        "confusion_matrix_test.png",
        "feature_importance.png",
    ):
        assert (reports_dir / "figures" / figure).exists(), figure

    metrics = json.loads((reports_dir / "metrics.json").read_text())
    for split in ("train", "val", "test"):
        assert split in metrics
    assert 0.0 <= metrics["threshold"] <= 1.0
    assert metrics["test"]["roc_auc"] > 0.6
    assert result["metrics"]["test"]["n_samples"] == metrics["test"]["n_samples"]


def test_bundle_roundtrip_and_input_validation(test_config, tmp_path, synthetic_df):
    run_training(test_config)
    bundle = ModelBundle.load(tmp_path / "models" / "model.joblib")

    raw = synthetic_df.drop(columns=["target", "timestamp"])
    proba = bundle.predict_proba(raw)
    assert proba.shape == (len(raw),)
    assert np.all((proba >= 0) & (proba <= 1))
    assert set(np.unique(bundle.predict(raw))) <= {0, 1}

    # Constant and almost-empty sensors must have been discarded by the preprocessing.
    used = list(bundle.model.feature_names_in_)
    assert "sensor_029" not in used
    assert "sensor_028" not in used

    # Column order must not matter, missing columns must be rejected explicitly.
    shuffled = raw[raw.columns[::-1]]
    np.testing.assert_allclose(bundle.predict_proba(shuffled), proba)
    with pytest.raises(ValueError, match="missing"):
        bundle.predict_proba(raw.drop(columns=["sensor_000"]))


def test_feature_importance_identifies_informative_sensors(test_config, tmp_path):
    run_training(test_config)
    bundle = ModelBundle.load(tmp_path / "models" / "model.joblib")

    top5 = set(bundle.feature_importance("gain").head(5).index)
    informative = {f"sensor_{i:03d}" for i in range(5)}
    assert len(top5 & informative) >= 2


def test_evaluation_reproduces_training_test_metrics(test_config, tmp_path):
    trained = run_training(test_config)
    evaluated = run_evaluation(test_config, split_name="test")

    assert evaluated["roc_auc"] == pytest.approx(trained["metrics"]["test"]["roc_auc"])
    assert evaluated["confusion_matrix"] == trained["metrics"]["test"]["confusion_matrix"]
    assert (tmp_path / "reports" / "evaluation" / "metrics_test.json").exists()


def test_training_with_hyperparameter_search(test_config, tmp_path):
    test_config["tuning"].update(enabled=True, n_iter=2, cv_splits=2)
    run_training(test_config)

    summary = json.loads((tmp_path / "reports" / "run_summary.json").read_text())
    tuning = summary["tuning"]
    assert tuning is not None
    assert "learning_rate" in tuning["best_params"]
    assert len(tuning["top_candidates"]) == 2


def test_stratified_strategy_runs(test_config, tmp_path):
    test_config["split"]["strategy"] = "stratified"
    result = run_training(test_config)
    assert result["metrics"]["test"]["roc_auc"] > 0.6


def test_predictions_file_is_aligned_with_test_split(test_config, tmp_path):
    result = run_training(test_config)
    predictions = pd.read_csv(tmp_path / "reports" / "predictions_test.csv", index_col="row_id")

    assert len(predictions) == result["metrics"]["test"]["n_samples"]
    assert set(predictions.columns) == {"y_true", "proba_fault", "y_pred"}


def test_training_with_feature_selection(test_config, tmp_path, synthetic_df):
    test_config["preprocessing"]["feature_selection"] = {"enabled": True, "top_k": 10}
    result = run_training(test_config)

    bundle = ModelBundle.load(tmp_path / "models" / "model.joblib")
    used = list(bundle.model.feature_names_in_)
    assert len(used) <= 10
    assert len(set(used) & {f"sensor_{i:03d}" for i in range(5)}) >= 3
    assert bundle.metadata["n_features_used"] == len(used)

    # Scoring raw data goes through the whole preprocessing (filter then selection).
    raw = synthetic_df.drop(columns=["target", "timestamp"])
    assert bundle.predict_proba(raw).shape == (len(raw),)
    assert result["metrics"]["test"]["roc_auc"] > 0.6

    summary = json.loads((tmp_path / "reports" / "run_summary.json").read_text())
    selection = summary["preprocessing"]["feature_selection"]
    assert selection["enabled"] is True
    assert selection["top_k"] == 10
    assert sorted(selection["selected_features"]) == sorted(used)


def test_metrics_contain_bootstrap_intervals_for_val_and_test_only(test_config, tmp_path):
    result = run_training(test_config)
    metrics = result["metrics"]

    assert "bootstrap" not in metrics["train"]
    for split in ("val", "test"):
        boot = metrics[split]["bootstrap"]
        auc = boot["metrics"]["roc_auc"]
        assert boot["n_boot"] == 100
        assert auc["lower"] <= auc["mean"] <= auc["upper"]
        assert 0.0 <= auc["lower"] and auc["upper"] <= 1.0


def test_bootstrap_can_be_disabled(test_config):
    test_config["evaluation"]["bootstrap"]["enabled"] = False
    result = run_training(test_config)
    assert "bootstrap" not in result["metrics"]["test"]
