"""Rolling-origin (expanding window) comparison of the model types.

With about a hundred faults, a single chronological test set holds only a handful of them and
cannot rank models reliably. The rolling-origin evaluation repeats the "train on the past,
predict the future" scheme on several successive blocks: the out-of-time predictions of all
blocks are pooled, which multiplies the number of faults used to judge each model.

Only threshold-free metrics (ROC AUC, average precision) are computed, since no validation set
is available to choose a decision threshold. Hyperparameters are not tuned: every model is
fitted with the default parameters of the configuration, which makes the comparison cheap
and fair.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from faultdet.config import resolve_path
from faultdet.data import Dataset, load_dataset
from faultdet.evaluation import bootstrap_metrics
from faultdet.features import build_preprocessor
from faultdet.model import (
    SUPPORTED_MODELS,
    build_estimator,
    check_model_type,
    compute_scale_pos_weight,
    default_params,
)
from faultdet.utils import ensure_dir, get_logger, save_json

logger = get_logger(__name__)


def chronological_order(dataset: Dataset) -> np.ndarray:
    """Row positions sorted by acquisition time (file order when there is no timestamp)."""
    if dataset.timestamps is not None:
        return np.argsort(dataset.timestamps.to_numpy(), kind="stable")
    return np.arange(len(dataset.X))


def make_backtest_folds(
    n_samples: int, n_folds: int, initial_fraction: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds over chronologically ordered rows.

    The first training window holds the oldest `initial_fraction` of the rows. The remaining
    rows are cut in `n_folds` successive test blocks; each fold is trained on everything that
    precedes its test block, so that the model never sees the future.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1.")
    if not 0.0 < initial_fraction < 1.0:
        raise ValueError("initial_fraction must be in (0, 1).")

    start = int(round(n_samples * initial_fraction))
    block = (n_samples - start) // n_folds
    if start < 1 or block < 1:
        raise ValueError("Dataset too small for the requested number of backtest folds.")

    folds = []
    for k in range(n_folds):
        begin = start + k * block
        end = start + (k + 1) * block if k < n_folds - 1 else n_samples
        folds.append((np.arange(0, begin), np.arange(begin, end)))
    return folds


def _fold_scores(y: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, proba)), float(average_precision_score(y, proba))


def backtest_model(
    model_type: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit one model type on every fold and collect the out-of-time predictions."""
    check_model_type(model_type)
    seed = int(cfg["project"]["seed"])
    model_cfg = cfg["model"]
    n_jobs = int(model_cfg.get("n_jobs", -1))
    params = default_params(model_cfg, model_type)
    n_trees = int((cfg.get("backtest") or {}).get("xgboost_n_estimators", 200))

    started = time.perf_counter()
    fold_rows: list[dict[str, Any]] = []
    pooled_y: list[np.ndarray] = []
    pooled_p: list[np.ndarray] = []

    for number, (train_idx, test_idx) in enumerate(folds, start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        if y_train.nunique() < 2:
            logger.warning(
                "[%s] fold %d skipped: single class in the training window", model_type, number
            )
            continue

        pipeline = Pipeline(
            [
                (
                    "prep",
                    build_preprocessor(
                        cfg["preprocessing"], seed=seed, n_jobs=n_jobs, model_type=model_type
                    ),
                ),
                (
                    "clf",
                    build_estimator(
                        model_type,
                        params,
                        scale_pos_weight=compute_scale_pos_weight(y_train),
                        n_estimators=n_trees,
                        seed=seed,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]

        auc, ap = _fold_scores(y_test.to_numpy(), proba)
        fold_rows.append(
            {
                "model": model_type,
                "fold": number,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_faults_test": int(y_test.sum()),
                "fault_rate_test": float(y_test.mean()),
                "roc_auc": auc,
                "average_precision": ap,
            }
        )
        pooled_y.append(y_test.to_numpy())
        pooled_p.append(proba)

    if not pooled_y:
        raise ValueError(f"No usable backtest fold for model '{model_type}'.")

    y_all = np.concatenate(pooled_y)
    p_all = np.concatenate(pooled_p)
    boot_cfg = (cfg.get("evaluation") or {}).get("bootstrap") or {}
    boot = bootstrap_metrics(
        y_all,
        p_all,
        threshold=0.5,
        n_boot=int(boot_cfg.get("n_boot", 1000)),
        confidence=float(boot_cfg.get("confidence", 0.95)),
        seed=seed,
    )["metrics"]

    fold_auc = np.array([r["roc_auc"] for r in fold_rows], dtype=float)
    summary = {
        "model": model_type,
        "n_folds_used": len(fold_rows),
        "n_samples": int(len(y_all)),
        "n_faults": int(y_all.sum()),
        "fault_rate": float(y_all.mean()),
        "pooled_roc_auc": float(roc_auc_score(y_all, p_all)),
        "pooled_roc_auc_lower": boot["roc_auc"]["lower"],
        "pooled_roc_auc_upper": boot["roc_auc"]["upper"],
        "pooled_average_precision": float(average_precision_score(y_all, p_all)),
        "pooled_average_precision_lower": boot["average_precision"]["lower"],
        "pooled_average_precision_upper": boot["average_precision"]["upper"],
        "mean_fold_roc_auc": float(np.nanmean(fold_auc)),
        "std_fold_roc_auc": float(np.nanstd(fold_auc)),
        "min_fold_roc_auc": float(np.nanmin(fold_auc)),
        "max_fold_roc_auc": float(np.nanmax(fold_auc)),
        "seconds": round(time.perf_counter() - started, 1),
    }
    summary["signal_detected"] = bool(summary["pooled_roc_auc_lower"] > 0.5)
    return {"summary": summary, "folds": fold_rows}


def run_backtest(
    cfg: dict[str, Any],
    model_types: list[str] | None = None,
    n_folds: int | None = None,
    initial_fraction: float | None = None,
) -> dict[str, Any]:
    """Compare several model types with the same rolling-origin protocol."""
    backtest_cfg = cfg.get("backtest") or {}
    models = list(model_types or backtest_cfg.get("models") or SUPPORTED_MODELS)
    for model_type in models:
        check_model_type(model_type)
    n_folds = int(n_folds or backtest_cfg.get("n_folds", 5))
    initial_fraction = float(initial_fraction or backtest_cfg.get("initial_train_fraction", 0.4))

    dataset = load_dataset(cfg)
    order = chronological_order(dataset)
    X = dataset.X.iloc[order].reset_index(drop=True)
    y = dataset.y.iloc[order].reset_index(drop=True)
    folds = make_backtest_folds(len(X), n_folds, initial_fraction)
    logger.info(
        "Backtest: %d samples, %d faults, %d folds (initial window %.0f%%), models: %s",
        len(X),
        int(y.sum()),
        len(folds),
        100 * initial_fraction,
        ", ".join(models),
    )

    summaries: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for model_type in models:
        result = backtest_model(model_type, X, y, folds, cfg)
        s = result["summary"]
        summaries.append(s)
        fold_rows.extend(result["folds"])
        logger.info(
            "%-20s | pooled AUC %.3f [%.3f, %.3f] | pooled AP %.3f | %d faults | %.0fs",
            model_type,
            s["pooled_roc_auc"],
            s["pooled_roc_auc_lower"],
            s["pooled_roc_auc_upper"],
            s["pooled_average_precision"],
            s["n_faults"],
            s["seconds"],
        )

    summaries.sort(key=lambda s: s["pooled_roc_auc"], reverse=True)
    return {
        "protocol": {
            "n_folds": len(folds),
            "initial_train_fraction": initial_fraction,
            "hyperparameters": "defaults of the configuration (no tuning)",
            "metrics": "pooled out-of-time predictions, threshold-free",
        },
        "summary": summaries,
        "folds": fold_rows,
    }


def format_markdown_table(result: dict[str, Any]) -> str:
    """Markdown table of the comparison, ready to paste in the README."""
    lines = [
        "| Modèle | ROC AUC groupée [IC 95 %] | PR AUC groupée [IC 95 %] "
        "| AUC moyenne par pli (écart-type) | Signal détecté |",
        "|---|---|---|---|---|",
    ]
    for s in result["summary"]:
        lines.append(
            f"| {s['model']} "
            f"| {s['pooled_roc_auc']:.3f} [{s['pooled_roc_auc_lower']:.3f} ; "
            f"{s['pooled_roc_auc_upper']:.3f}] "
            f"| {s['pooled_average_precision']:.3f} [{s['pooled_average_precision_lower']:.3f} ; "
            f"{s['pooled_average_precision_upper']:.3f}] "
            f"| {s['mean_fold_roc_auc']:.3f} ({s['std_fold_roc_auc']:.3f}) "
            f"| {'oui' if s['signal_detected'] else 'non'} |"
        )
    first = result["summary"][0]
    lines.append("")
    lines.append(
        f"Taux de défauts des blocs de test : {first['fault_rate']:.3f} "
        f"({first['n_faults']} défauts sur {first['n_samples']} lots). "
        "Une précision moyenne proche de ce taux correspond au hasard."
    )
    return "\n".join(lines)


def write_comparison(result: dict[str, Any], output_dir: str | Path) -> Path:
    """Write the comparison as JSON, CSV and Markdown files."""
    directory = ensure_dir(resolve_path(output_dir))
    save_json(result, directory / "backtest.json")
    pd.DataFrame(result["summary"]).to_csv(directory / "backtest_summary.csv", index=False)
    pd.DataFrame(result["folds"]).to_csv(directory / "backtest_folds.csv", index=False)
    (directory / "backtest_summary.md").write_text(
        format_markdown_table(result) + "\n", encoding="utf-8"
    )
    return directory


def run_experiments(
    named_configs: list[tuple[str, dict[str, Any]]],
    model_types: list[str] | None = None,
    n_folds: int | None = None,
    initial_fraction: float | None = None,
) -> dict[str, Any]:
    """Run the rolling-origin comparison for several configurations and gather the results.

    Each configuration is a variant of the pipeline (feature selection, drift filter, ...).
    The result holds one row per (configuration, model type), sorted by pooled ROC AUC.
    """
    if not named_configs:
        raise ValueError("At least one configuration is required.")

    rows: list[dict[str, Any]] = []
    for name, cfg in named_configs:
        logger.info("=== Experiment: %s ===", name)
        result = run_backtest(
            cfg, model_types=model_types, n_folds=n_folds, initial_fraction=initial_fraction
        )
        for summary in result["summary"]:
            rows.append({"experiment": name, **summary})

    rows.sort(key=lambda r: r["pooled_roc_auc"], reverse=True)
    return {"n_experiments": len(named_configs), "rows": rows}


def format_experiments_table(result: dict[str, Any]) -> str:
    """Markdown table of all the experiments, best pooled ROC AUC first."""
    lines = [
        "| Expérience | Modèle | ROC AUC groupée [IC 95 %] | PR AUC groupée | "
        "AUC par pli : moyenne (écart-type) | Signal |",
        "|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        lines.append(
            f"| {r['experiment']} | {r['model']} "
            f"| {r['pooled_roc_auc']:.3f} [{r['pooled_roc_auc_lower']:.3f} ; "
            f"{r['pooled_roc_auc_upper']:.3f}] "
            f"| {r['pooled_average_precision']:.3f} "
            f"| {r['mean_fold_roc_auc']:.3f} ({r['std_fold_roc_auc']:.3f}) "
            f"| {'oui' if r['signal_detected'] else 'non'} |"
        )
    first = result["rows"][0]
    lines.append("")
    lines.append(
        f"Taux de défauts des blocs de test : {first['fault_rate']:.3f}. "
        f"{len(result['rows'])} variantes ont été comparées sur les mêmes données : "
        "la meilleure est avantagée par ce choix et son score est légèrement optimiste. "
        "Ne retenir une variante que si son avance sur les autres dépasse nettement la largeur "
        "des intervalles."
    )
    return "\n".join(lines)


def write_experiments(result: dict[str, Any], output_dir: str | Path) -> Path:
    """Write the experiments as JSON, CSV and Markdown files."""
    directory = ensure_dir(resolve_path(output_dir))
    save_json(result, directory / "experiments.json")
    pd.DataFrame(result["rows"]).to_csv(directory / "experiments_summary.csv", index=False)
    (directory / "experiments_summary.md").write_text(
        format_experiments_table(result) + "\n", encoding="utf-8"
    )
    return directory
