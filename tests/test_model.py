from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faultdet.evaluation import compute_metrics
from faultdet.model import compute_scale_pos_weight, select_threshold


def test_early_stopping_metric_is_monitored_last():
    from faultdet.model import build_classifier

    clf = build_classifier(
        {}, n_estimators=10, early_stopping_rounds=5, early_stopping_metric="auc"
    )
    assert clf.get_params()["eval_metric"][-1] == "auc"
    assert sorted(clf.get_params()["eval_metric"]) == ["auc", "aucpr", "logloss"]

    with pytest.raises(ValueError):
        build_classifier({}, n_estimators=10, early_stopping_metric="rmse")


def test_config_rejects_unknown_early_stopping_metric():
    from faultdet.config import load_config

    cfg = load_config("configs/config.yaml")
    cfg["model"]["early_stopping_metric"] = "accuracy"
    from faultdet.config import validate_config

    with pytest.raises(ValueError, match="early_stopping_metric"):
        validate_config(cfg)


def test_scale_pos_weight_is_negative_to_positive_ratio():
    y = pd.Series([0] * 90 + [1] * 10)
    assert compute_scale_pos_weight(y) == pytest.approx(9.0)


def test_scale_pos_weight_requires_positives():
    with pytest.raises(ValueError):
        compute_scale_pos_weight(pd.Series([0, 0, 0]))


def test_select_threshold_on_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold, fbeta = select_threshold(y, proba, beta=1.0)

    assert threshold == pytest.approx(0.8)
    assert fbeta == pytest.approx(1.0)


def test_higher_beta_favours_recall():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    proba = np.clip(0.25 * y + rng.normal(0.3, 0.15, size=500), 0, 1)

    t_f1, _ = select_threshold(y, proba, beta=1.0)
    t_f3, _ = select_threshold(y, proba, beta=3.0)

    assert t_f3 <= t_f1


def test_compute_metrics_confusion_matrix_and_rates():
    y = np.array([0, 0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.6, 0.2, 0.3, 0.9, 0.4])
    metrics = compute_metrics(y, proba, threshold=0.5)

    assert metrics["confusion_matrix"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["false_alarm_rate"] == pytest.approx(0.25)
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_compute_metrics_handles_single_class():
    metrics = compute_metrics(np.zeros(5, dtype=int), np.linspace(0, 1, 5), threshold=0.5)
    assert np.isnan(metrics["roc_auc"])
