"""Synthetic generator of industrial process data, used for smoke tests and unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_process_data(
    n_samples: int = 1500,
    n_features: int = 60,
    fault_rate: float = 0.07,
    missing_rate: float = 0.04,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate chronologically ordered sensor readings with rare, process-driven faults.

    The data mimic the main difficulties of real manufacturing data: correlated sensors,
    slow drift, missing readings, constant and almost-empty sensors, strong class imbalance
    and a non-linear relationship between a few sensors and the fault.
    """
    if n_features < 10:
        raise ValueError("n_features must be at least 10.")
    if not 0 < fault_rate < 0.5:
        raise ValueError("fault_rate must be in (0, 0.5).")

    rng = np.random.default_rng(seed)

    # Correlated sensors driven by a few latent process factors.
    n_latent = max(3, n_features // 10)
    latent = rng.normal(size=(n_samples, n_latent))
    loadings = rng.normal(scale=0.8, size=(n_latent, n_features))
    X = latent @ loadings + rng.normal(scale=0.6, size=(n_samples, n_features))

    # Slow drift on one sensor that has no causal link with the fault.
    X[:, 5] += 1.5 * np.linspace(0.0, 1.0, n_samples)

    # Fault mechanism: threshold, interaction and magnitude effects on sensors 0 to 4.
    z = (X - X.mean(axis=0)) / X.std(axis=0)
    score = (
        1.2 * (z[:, 0] > 0.8)
        + 0.9 * np.tanh(z[:, 1] * z[:, 2])
        + 0.7 * np.abs(z[:, 3])
        + 0.5 * z[:, 4]
        + rng.normal(scale=0.35, size=n_samples)
    )
    y = (score >= np.quantile(score, 1.0 - fault_rate)).astype(int)

    # Data quality issues.
    X[:, -1] = 3.14  # constant sensor
    X[rng.random(n_samples) < 0.70, -2] = np.nan  # sensor that is mostly missing
    X[rng.random(X.shape) < missing_rate] = np.nan  # random missing readings

    columns = [f"sensor_{i:03d}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=columns)
    df["timestamp"] = pd.date_range("2008-07-19", periods=n_samples, freq="h")
    df["target"] = y
    return df
