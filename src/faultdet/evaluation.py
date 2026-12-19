"""Metrics and figures used to assess the fault detection model."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from faultdet.utils import ensure_dir  # noqa: E402

if TYPE_CHECKING:
    from faultdet.data import Split
    from faultdet.model import ModelBundle


def _safe_score(fn: Any, y_true: np.ndarray, proba: np.ndarray) -> float:
    try:
        return float(fn(y_true, proba))
    except ValueError:
        return float("nan")


def compute_metrics(y_true: Any, proba: Any, threshold: float) -> dict[str, Any]:
    """Threshold-free and threshold-dependent metrics for a binary fault detector."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "n_samples": int(len(y_true)),
        "n_faults": int(y_true.sum()),
        "fault_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "roc_auc": _safe_score(roc_auc_score, y_true, proba),
        "average_precision": _safe_score(average_precision_score, y_true, proba),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan"),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


BOOTSTRAP_METRICS = ("roc_auc", "average_precision", "precision", "recall", "f1", "mcc")


def bootstrap_metrics(
    y_true: Any,
    proba: Any,
    threshold: float,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Percentile bootstrap confidence intervals for the main metrics.

    Rows are resampled with replacement and every metric is recomputed on each resample;
    the interval is made of the corresponding quantiles. Resamples containing a single
    class are skipped because most metrics are undefined for them.

    The interval only reflects the sampling uncertainty of the evaluated set (it is wide
    when there are few faults). It does not capture the variability due to model fitting.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1).")

    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in BOOTSTRAP_METRICS}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max():
            continue
        pred = pb >= threshold
        tp = float(np.sum(pred & (yb == 1)))
        fp = float(np.sum(pred & (yb == 0)))
        fn = float(np.sum(~pred & (yb == 1)))
        tn = float(np.sum(~pred & (yb == 0)))
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0

        samples["roc_auc"].append(float(roc_auc_score(yb, pb)))
        samples["average_precision"].append(float(average_precision_score(yb, pb)))
        samples["precision"].append(precision)
        samples["recall"].append(recall)
        samples["f1"].append(f1)
        samples["mcc"].append(float(mcc))

    n_valid = len(samples["roc_auc"])
    alpha = (1.0 - confidence) / 2.0
    summary: dict[str, Any] = {}
    for name, values in samples.items():
        if values:
            arr = np.asarray(values)
            summary[name] = {
                "mean": float(arr.mean()),
                "lower": float(np.quantile(arr, alpha)),
                "upper": float(np.quantile(arr, 1.0 - alpha)),
            }
        else:
            summary[name] = {"mean": float("nan"), "lower": float("nan"), "upper": float("nan")}

    return {
        "n_boot": int(n_boot),
        "n_valid_resamples": int(n_valid),
        "confidence": float(confidence),
        "metrics": summary,
    }


def _finalise(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true: Any, proba: Any, path: Path, title: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"XGBoost (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random classifier")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    _finalise(fig, path)


def plot_precision_recall_curve(y_true: Any, proba: Any, path: Path, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    prevalence = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(recall, precision, lw=2, label=f"XGBoost (AP = {ap:.3f})")
    ax.axhline(prevalence, ls="--", color="grey", label=f"Fault rate ({prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    _finalise(fig, path)


def plot_confusion_matrix(cm: dict[str, int], path: Path, title: str) -> None:
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Normal", "Fault"])
    ax.set_yticks([0, 1], labels=["Normal", "Fault"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    threshold = matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _finalise(fig, path)


def plot_feature_importance(
    importance: pd.Series,
    path: Path,
    top_n: int = 20,
    title: str = "Feature importance (gain)",
    xlabel: str = "Average gain",
) -> None:
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(top) + 1.5))
    ax.barh(top.index.astype(str), top.to_numpy(), color="#2b6cb0")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    _finalise(fig, path)


def evaluate_split(
    bundle: ModelBundle,
    split: Split,
    name: str,
    figures_dir: str | Path | None = None,
    bootstrap_cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray]:
    """Score a split, compute the metrics and optionally save figures and bootstrap intervals.

    Bootstrap intervals are computed when `bootstrap_cfg` is given with `enabled: true`
    and the split contains both classes.
    """
    proba = bundle.predict_proba(split.X)
    metrics = compute_metrics(split.y, proba, bundle.threshold)

    if bootstrap_cfg and bootstrap_cfg.get("enabled", False) and split.y.nunique() == 2:
        metrics["bootstrap"] = bootstrap_metrics(
            split.y,
            proba,
            bundle.threshold,
            n_boot=int(bootstrap_cfg.get("n_boot", 1000)),
            confidence=float(bootstrap_cfg.get("confidence", 0.95)),
            seed=seed,
        )

    if figures_dir is not None and split.y.nunique() == 2:
        directory = ensure_dir(figures_dir)
        plot_roc_curve(split.y, proba, directory / f"roc_curve_{name}.png", f"ROC curve ({name})")
        plot_precision_recall_curve(
            split.y, proba, directory / f"precision_recall_curve_{name}.png",
            f"Precision-recall curve ({name})",
        )
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            directory / f"confusion_matrix_{name}.png",
            f"Confusion matrix ({name}, threshold = {bundle.threshold:.3f})",
        )
    return metrics, proba
