from __future__ import annotations

import pytest

from faultdet.config import load_config
from faultdet.synthetic import make_synthetic_process_data


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic_process_data(n_samples=1200, n_features=30, fault_rate=0.08, seed=0)


@pytest.fixture()
def synthetic_csv(tmp_path, synthetic_df):
    path = tmp_path / "synthetic.csv"
    synthetic_df.to_csv(path, index=False)
    return path


@pytest.fixture()
def test_config(tmp_path, synthetic_csv):
    """Fast configuration pointing to the synthetic CSV and writing into tmp_path."""
    cfg = load_config("configs/config.yaml")
    cfg["data"]["dataset"] = "custom"
    cfg["data"]["custom"].update(
        path=str(synthetic_csv), target="target", timestamp="timestamp"
    )
    cfg["tuning"]["enabled"] = False
    cfg["preprocessing"]["feature_selection"] = {"enabled": False, "top_k": 10}
    cfg["evaluation"]["bootstrap"].update(n_boot=100)
    cfg["backtest"].update(n_folds=3, xgboost_n_estimators=40)
    cfg["model"]["other_params"]["random_forest"]["n_estimators"] = 60
    cfg["model"]["other_params"]["extra_trees"]["n_estimators"] = 60
    cfg["model"]["ensemble"]["xgboost_n_estimators"] = 40
    cfg["model"]["n_estimators_max"] = 80
    cfg["model"]["early_stopping_rounds"] = 10
    cfg["model"]["n_jobs"] = 2
    cfg["output"] = {
        "models_dir": str(tmp_path / "models"),
        "reports_dir": str(tmp_path / "reports"),
    }
    return cfg
