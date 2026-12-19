from __future__ import annotations

import json

import numpy as np
import pytest

from faultdet.config import validate_config
from faultdet.features import build_preprocessor
from faultdet.model import (
    SUPPORTED_MODELS,
    ModelBundle,
    build_estimator,
    check_model_type,
    default_params,
)
from faultdet.pipeline import run_training

BASE_PREPROCESSING = {"max_missing_ratio": 0.5, "drop_constant": True}


def test_check_model_type_rejects_unknown_models():
    for name in SUPPORTED_MODELS:
        assert check_model_type(name) == name
    with pytest.raises(ValueError, match="Unknown model type"):
        check_model_type("svm")


def test_default_params_come_from_the_right_config_section():
    cfg = {
        "params": {"max_depth": 3, "n_estimators": 999},
        "other_params": {"random_forest": {"max_depth": 6}},
    }
    assert default_params(cfg, "xgboost") == {"max_depth": 3}  # n_estimators is set separately
    assert default_params(cfg, "random_forest") == {"max_depth": 6}
    assert default_params(cfg, "logistic_regression") == {}


@pytest.mark.parametrize(
    ("model_type", "expected_steps"),
    [
        ("xgboost", ["filter"]),
        ("random_forest", ["filter", "impute"]),
        ("extra_trees", ["filter", "impute"]),
        ("logistic_regression", ["filter", "impute", "scale"]),
    ],
)
def test_preprocessing_steps_depend_on_the_model(model_type, expected_steps):
    pipeline = build_preprocessor(BASE_PREPROCESSING, model_type=model_type)
    assert [name for name, _ in pipeline.steps] == expected_steps


@pytest.mark.parametrize("model_type", SUPPORTED_MODELS)
def test_every_model_fits_on_data_with_missing_values(model_type, synthetic_df):
    X = synthetic_df.drop(columns=["target", "timestamp"])
    y = synthetic_df["target"]
    assert X.isna().any().any()

    prep = build_preprocessor(BASE_PREPROCESSING, seed=0, n_jobs=1, model_type=model_type)
    Xt = prep.fit_transform(X, y)
    if model_type != "xgboost":
        assert not Xt.isna().any().any()  # imputed

    params = {"n_estimators": 30} if "forest" in model_type or "trees" in model_type else {}
    estimator = build_estimator(model_type, params, n_estimators=30, seed=0, n_jobs=1)
    estimator.fit(Xt, y)
    proba = estimator.predict_proba(Xt)[:, 1]
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_logistic_regression_inputs_are_standardised(synthetic_df):
    X = synthetic_df.drop(columns=["target", "timestamp"])
    y = synthetic_df["target"]
    prep = build_preprocessor(BASE_PREPROCESSING, model_type="logistic_regression")
    Xt = prep.fit_transform(X, y)

    assert np.allclose(Xt.mean(), 0.0, atol=1e-6)
    assert np.allclose(Xt.std(ddof=0).median(), 1.0, atol=1e-6)


@pytest.mark.parametrize("model_type", ["logistic_regression", "random_forest", "extra_trees"])
def test_full_training_with_other_models(model_type, test_config, tmp_path, synthetic_df):
    test_config["model"]["type"] = model_type
    result = run_training(test_config)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    assert (models_dir / "model.joblib").exists()
    assert not (models_dir / "xgb_model.json").exists()  # native format is XGBoost only
    assert (reports_dir / "figures" / "feature_importance.png").exists()
    assert result["metrics"]["test"]["roc_auc"] > 0.55

    bundle = ModelBundle.load(models_dir / "model.joblib")
    assert bundle.model_type == model_type
    raw = synthetic_df.drop(columns=["target", "timestamp"])
    assert bundle.predict_proba(raw).shape == (len(raw),)

    importance = bundle.feature_importance()
    assert len(importance) == len(bundle.model.feature_names_in_)
    assert importance.iloc[0] >= importance.iloc[-1] >= 0

    summary = json.loads((reports_dir / "run_summary.json").read_text())
    assert summary["model_type"] == model_type


def test_training_with_tuning_for_a_forest(test_config, tmp_path):
    test_config["model"]["type"] = "random_forest"
    test_config["tuning"].update(enabled=True, n_iter=2, cv_splits=2)
    run_training(test_config)

    summary = json.loads((tmp_path / "reports" / "run_summary.json").read_text())
    best = summary["tuning"]["best_params"]
    assert {"n_estimators", "max_depth", "min_samples_leaf", "max_features"} <= set(best)
    assert summary["final_params"]["n_estimators"] == best["n_estimators"]  # kept for forests


def test_config_rejects_unknown_model_type(test_config):
    test_config["model"]["type"] = "svm"
    with pytest.raises(ValueError, match="model.type"):
        validate_config(test_config)
