"""End-to-end training and evaluation workflows."""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn
import xgboost

from faultdet.config import resolve_path
from faultdet.data import Splits, load_dataset, profile_dataset, split_dataset
from faultdet.evaluation import evaluate_split, plot_feature_importance
from faultdet.model import (
    SEARCH_SPACES,
    ModelBundle,
    check_model_type,
    compute_scale_pos_weight,
    default_params,
    fit_classifier,
    select_threshold,
    tune_hyperparameters,
)
from faultdet.utils import ensure_dir, get_logger, save_json, set_seed

logger = get_logger(__name__)

MODEL_FILENAME = "model.joblib"
NATIVE_MODEL_FILENAME = "xgb_model.json"


def _log_metrics(name: str, m: dict[str, Any]) -> None:
    logger.info(
        "%-5s | AUC %.3f | AP %.3f | precision %.3f | recall %.3f | F1 %.3f | MCC %.3f",
        name,
        m["roc_auc"],
        m["average_precision"],
        m["precision"],
        m["recall"],
        m["f1"],
        m["mcc"],
    )
    boot = m.get("bootstrap")
    if boot:
        auc, ap = boot["metrics"]["roc_auc"], boot["metrics"]["average_precision"]
        logger.info(
            "%-5s | %.0f%% bootstrap interval | AUC [%.3f, %.3f] | AP [%.3f, %.3f]",
            name,
            100 * boot["confidence"],
            auc["lower"],
            auc["upper"],
            ap["lower"],
            ap["upper"],
        )


def _bootstrap_cfg(cfg: dict[str, Any]) -> dict[str, Any] | None:
    return (cfg.get("evaluation") or {}).get("bootstrap")


def _make_splits(cfg: dict[str, Any], seed: int) -> tuple[Any, Splits]:
    dataset = load_dataset(cfg)
    split_cfg = cfg["split"]
    splits = split_dataset(
        dataset,
        strategy=split_cfg["strategy"],
        val_size=split_cfg["val_size"],
        test_size=split_cfg["test_size"],
        seed=seed,
    )
    for name, part in splits.items():
        logger.info(
            "Split %-5s | %5d samples | %4d faults (%.2f%%)",
            name,
            len(part.y),
            int(part.y.sum()),
            100.0 * float(part.y.mean()),
        )
    return dataset, splits


def run_training(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train, calibrate the decision threshold, evaluate and persist the model."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    models_dir = ensure_dir(resolve_path(cfg["output"]["models_dir"]))
    reports_dir = ensure_dir(resolve_path(cfg["output"]["reports_dir"]))
    figures_dir = ensure_dir(reports_dir / "figures")

    # 1. Data ---------------------------------------------------------------
    dataset, splits = _make_splits(cfg, seed)
    profile = profile_dataset(dataset, cfg["preprocessing"]["max_missing_ratio"])
    save_json(profile, reports_dir / "data_profile.json")
    logger.info(
        "Dataset: %d samples, %d features, fault rate %.2f%%, missing values %.2f%%",
        profile["n_samples"],
        profile["n_features"],
        100 * profile["fault_rate"],
        100 * profile["overall_missing_ratio"],
    )

    # 2. Hyperparameters ----------------------------------------------------
    model_cfg = cfg["model"]
    n_jobs = int(model_cfg.get("n_jobs", -1))
    model_type = check_model_type(model_cfg.get("type", "xgboost"))
    params = default_params(model_cfg, model_type)
    logger.info("Model type: %s", model_type)
    use_spw = model_cfg.get("use_scale_pos_weight", True)
    scale_pos_weight = compute_scale_pos_weight(splits.train.y) if use_spw else 1.0
    logger.info("scale_pos_weight = %.2f", scale_pos_weight)

    tuning_report = None
    tunable = model_type in SEARCH_SPACES
    if cfg["tuning"]["enabled"] and not tunable:
        logger.info("No hyperparameter search for '%s': default parameters are used.", model_type)
    if cfg["tuning"]["enabled"] and tunable:
        tuning_report = tune_hyperparameters(
            splits.train.X,
            splits.train.y,
            preprocessing_cfg=cfg["preprocessing"],
            base_params=params,
            tuning_cfg=cfg["tuning"],
            scale_pos_weight=scale_pos_weight,
            temporal=cfg["split"]["strategy"] == "temporal",
            seed=seed,
            n_jobs=n_jobs,
            model_type=model_type,
        )
        tuned = tuning_report["best_params"]
        # XGBoost: the number of trees is set by early stopping, not by the search.
        for key, value in tuned.items():
            if model_type == "xgboost" and key == "n_estimators":
                continue
            params[key] = value

    # 3. Final fit with early stopping on the validation set -----------------
    preprocessor, classifier = fit_classifier(
        splits.train.X,
        splits.train.y,
        splits.val.X,
        splits.val.y,
        preprocessing_cfg=cfg["preprocessing"],
        params=params,
        n_estimators=(
            int((model_cfg.get("ensemble") or {}).get("xgboost_n_estimators", 200))
            if model_type == "ensemble"
            else int(model_cfg["n_estimators_max"])
        ),
        early_stopping_rounds=int(model_cfg["early_stopping_rounds"]),
        scale_pos_weight=scale_pos_weight,
        early_stopping_metric=model_cfg.get("early_stopping_metric", "logloss"),
        seed=seed,
        n_jobs=n_jobs,
        model_type=model_type,
    )

    bundle = ModelBundle(
        preprocessor=preprocessor,
        model=classifier,
        threshold=0.5,
        feature_names_in=list(splits.train.X.columns),
        model_type=model_type,
        metadata={
            "model_type": model_type,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "n_features_in": len(splits.train.X.columns),
            "n_features_used": len(classifier.feature_names_in_),
            "best_iteration": getattr(classifier, "best_iteration", None),
        },
    )

    # 4. Decision threshold chosen on the validation set only ----------------
    beta = float(cfg["threshold"]["beta"])
    proba_val = bundle.predict_proba(splits.val.X)
    threshold, val_fbeta = select_threshold(splits.val.y, proba_val, beta=beta)
    bundle.threshold = threshold
    logger.info("Decision threshold = %.4f (validation F%.1f = %.3f)", threshold, beta, val_fbeta)

    # 5. Evaluation ----------------------------------------------------------
    metrics: dict[str, Any] = {
        "threshold": threshold,
        "threshold_selection": {"split": "val", "beta": beta, "fbeta": val_fbeta},
    }
    predictions_test = None
    for name, part in splits.items():
        is_train = name == "train"
        split_metrics, proba = evaluate_split(
            bundle,
            part,
            name,
            None if is_train else figures_dir,
            bootstrap_cfg=None if is_train else _bootstrap_cfg(cfg),
            seed=seed,
        )
        metrics[name] = split_metrics
        _log_metrics(name, split_metrics)
        if name == "test":
            predictions_test = pd.DataFrame(
                {
                    "y_true": part.y.to_numpy(),
                    "proba_fault": proba,
                    "y_pred": (proba >= threshold).astype(int),
                },
                index=part.X.index,
            )
            predictions_test.index.name = "row_id"

    column_filter = preprocessor.named_steps["filter"]
    selector = preprocessor.named_steps.get("select")
    drift_filter = preprocessor.named_steps.get("drift")
    logger.info(
        "Features: %d after filtering, %d used by the model",
        len(column_filter.columns_out_),
        len(classifier.feature_names_in_),
    )

    importance = bundle.feature_importance("gain")
    importance_title, importance_label = bundle.importance_labels()
    plot_feature_importance(
        importance,
        figures_dir / "feature_importance.png",
        title=importance_title,
        xlabel=importance_label,
    )

    # 6. Persistence ---------------------------------------------------------
    model_path = bundle.save(models_dir / MODEL_FILENAME)
    if model_type == "xgboost":
        classifier.save_model(models_dir / NATIVE_MODEL_FILENAME)
    save_json(metrics, reports_dir / "metrics.json")
    importance.to_csv(reports_dir / "feature_importance.csv", header=True, index_label="feature")
    predictions_test.to_csv(reports_dir / "predictions_test.csv")
    save_json(
        {
            "config": cfg,
            "model_type": model_type,
            "final_params": params,
            "scale_pos_weight": scale_pos_weight,
            "tuning": tuning_report,
            "preprocessing": {
                "dropped_for_missing_values": column_filter.dropped_missing_,
                "dropped_as_constant": column_filter.dropped_constant_,
                "n_features_after_filter": len(column_filter.columns_out_),
                "drift_filter": {
                    "enabled": drift_filter is not None,
                    "dropped_sensors": None if drift_filter is None else drift_filter.dropped_,
                    "top_drift_scores": (
                        None
                        if drift_filter is None
                        else drift_filter.scores_.head(20).round(4).to_dict()
                    ),
                },
                "feature_selection": {
                    "enabled": selector is not None,
                    "top_k": None if selector is None else int(selector.top_k),
                    "selected_features": (
                        None if selector is None else list(selector.columns_out_)
                    ),
                },
            },
            "metadata": bundle.metadata,
        },
        reports_dir / "run_summary.json",
    )
    logger.info("Model saved to %s", model_path)
    logger.info("Reports saved to %s", reports_dir)
    return {"metrics": metrics, "model_path": str(model_path), "reports_dir": str(reports_dir)}


def run_evaluation(
    cfg: dict[str, Any],
    model_path: str | Path | None = None,
    split_name: str = "test",
) -> dict[str, Any]:
    """Re-evaluate a saved model on one split rebuilt from the configuration."""
    if split_name not in {"train", "val", "test"}:
        raise ValueError("split_name must be 'train', 'val' or 'test'.")

    seed = int(cfg["project"]["seed"])
    path = (
        resolve_path(model_path)
        if model_path
        else resolve_path(cfg["output"]["models_dir"]) / MODEL_FILENAME
    )
    bundle = ModelBundle.load(path)
    _, splits = _make_splits(cfg, seed)
    part = getattr(splits, split_name)

    out_dir = ensure_dir(resolve_path(cfg["output"]["reports_dir"]) / "evaluation")
    metrics, _ = evaluate_split(
        bundle,
        part,
        split_name,
        out_dir / "figures",
        bootstrap_cfg=_bootstrap_cfg(cfg) if split_name != "train" else None,
        seed=seed,
    )
    save_json(metrics, out_dir / f"metrics_{split_name}.json")
    _log_metrics(split_name, metrics)
    return metrics
