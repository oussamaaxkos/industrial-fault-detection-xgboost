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
    importance: pd.Series, path: Path, top_n: int = 20, title: str = "Feature importance (gain)"
) -> None:
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(top) + 1.5))
    ax.barh(top.index.astype(str), top.to_numpy(), color="#2b6cb0")
    ax.set_xlabel("Average gain")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    _finalise(fig, path)


def evaluate_split(
    bundle: ModelBundle,
    split: Split,
    name: str,
    figures_dir: str | Path | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Score a split, compute the metrics and optionally save the diagnostic figures."""
    proba = bundle.predict_proba(split.X)
    metrics = compute_metrics(split.y, proba, bundle.threshold)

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
