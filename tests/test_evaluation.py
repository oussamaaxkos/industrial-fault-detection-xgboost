from __future__ import annotations

import numpy as np
import pytest

from faultdet.evaluation import bootstrap_metrics, compute_metrics


@pytest.fixture()
def scores():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.15).astype(int)
    proba = np.clip(0.35 * y + rng.normal(0.3, 0.2, size=400), 0, 1)
    return y, proba


def test_bootstrap_interval_brackets_the_point_estimate(scores):
    y, proba = scores
    point = compute_metrics(y, proba, threshold=0.5)
    boot = bootstrap_metrics(y, proba, threshold=0.5, n_boot=300, seed=1)

    auc = boot["metrics"]["roc_auc"]
    assert auc["lower"] <= point["roc_auc"] <= auc["upper"]
    assert boot["n_valid_resamples"] == 300
    assert set(boot["metrics"]) == {
        "roc_auc", "average_precision", "precision", "recall", "f1", "mcc"
    }


def test_bootstrap_is_reproducible(scores):
    y, proba = scores
    a = bootstrap_metrics(y, proba, 0.5, n_boot=100, seed=7)
    b = bootstrap_metrics(y, proba, 0.5, n_boot=100, seed=7)
    assert a == b


def test_bootstrap_is_wider_with_fewer_faults(scores):
    y, proba = scores
    small = np.concatenate([np.where(y == 1)[0][:8], np.where(y == 0)[0][:120]])

    wide = bootstrap_metrics(y[small], proba[small], 0.5, n_boot=300, seed=0)["metrics"]["roc_auc"]
    narrow = bootstrap_metrics(y, proba, 0.5, n_boot=300, seed=0)["metrics"]["roc_auc"]
    assert (wide["upper"] - wide["lower"]) > (narrow["upper"] - narrow["lower"])


def test_bootstrap_interval_of_a_random_model_contains_chance_level():
    rng = np.random.default_rng(3)
    y = np.zeros(235, dtype=int)
    y[:9] = 1  # only 9 faults, like a small test set
    proba = rng.random(235)

    auc = bootstrap_metrics(y, proba, 0.5, n_boot=500, seed=0)["metrics"]["roc_auc"]
    assert auc["lower"] < 0.5 < auc["upper"]


def test_bootstrap_input_validation(scores):
    y, proba = scores
    with pytest.raises(ValueError):
        bootstrap_metrics(y, proba, 0.5, n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_metrics(y, proba, 0.5, confidence=1.5)
