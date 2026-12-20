"""Configuration loading, validation and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_SECTIONS = (
    "project",
    "data",
    "split",
    "preprocessing",
    "model",
    "tuning",
    "threshold",
    "output",
)


def resolve_path(path: str | Path) -> Path:
    """Return an absolute path; relative paths are anchored at the project root."""
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _read_yaml(path: Path) -> dict:
    """Read a YAML file, resolving the optional `extends` key recursively."""
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    parent = cfg.pop("extends", None)
    if parent:
        base = _read_yaml(path.parent / parent)
        cfg = _deep_update(base, cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """Fail early with an explicit message when the configuration is inconsistent."""
    missing = [section for section in REQUIRED_SECTIONS if section not in cfg]
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(missing)}")

    if cfg["data"]["dataset"] not in {"secom", "custom"}:
        raise ValueError("data.dataset must be 'secom' or 'custom'")

    if cfg["split"]["strategy"] not in {"temporal", "stratified"}:
        raise ValueError("split.strategy must be 'temporal' or 'stratified'")

    val_size, test_size = cfg["split"]["val_size"], cfg["split"]["test_size"]
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError("split.val_size and split.test_size must be in (0, 1) and sum to < 1")

    if not 0 <= cfg["preprocessing"]["max_missing_ratio"] <= 1:
        raise ValueError("preprocessing.max_missing_ratio must be in [0, 1]")

    from faultdet.model import SUPPORTED_MODELS  # local import: avoids loading XGBoost eagerly

    supported = SUPPORTED_MODELS
    if cfg["model"].get("type", "xgboost") not in supported:
        raise ValueError(f"model.type must be one of {supported}")

    backtest = cfg.get("backtest") or {}
    if backtest:
        if int(backtest.get("n_folds", 5)) < 1:
            raise ValueError("backtest.n_folds must be at least 1")
        if not 0 < float(backtest.get("initial_train_fraction", 0.4)) < 1:
            raise ValueError("backtest.initial_train_fraction must be in (0, 1)")
        unknown = [m for m in backtest.get("models", []) if m not in supported]
        if unknown:
            raise ValueError(f"backtest.models contains unknown model types: {unknown}")

    if cfg["model"].get("early_stopping_metric", "logloss") not in {"logloss", "auc", "aucpr"}:
        raise ValueError("model.early_stopping_metric must be 'logloss', 'auc' or 'aucpr'")

    selection = cfg["preprocessing"].get("feature_selection") or {}
    if selection.get("enabled", False) and int(selection.get("top_k", 0)) < 1:
        raise ValueError("preprocessing.feature_selection.top_k must be at least 1")

    drift = cfg["preprocessing"].get("drift_filter") or {}
    if drift.get("enabled", False):
        if not 0 < float(drift.get("max_ks", 0.3)) <= 1:
            raise ValueError("preprocessing.drift_filter.max_ks must be in (0, 1]")
        if not 0 <= float(drift.get("max_drop_ratio", 0.5)) < 1:
            raise ValueError("preprocessing.drift_filter.max_drop_ratio must be in [0, 1)")

    bootstrap = (cfg.get("evaluation") or {}).get("bootstrap") or {}
    if bootstrap.get("enabled", False):
        if int(bootstrap.get("n_boot", 1000)) < 100:
            raise ValueError("evaluation.bootstrap.n_boot must be at least 100")
        if not 0 < float(bootstrap.get("confidence", 0.95)) < 1:
            raise ValueError("evaluation.bootstrap.confidence must be in (0, 1)")

    if cfg["threshold"]["beta"] <= 0:
        raise ValueError("threshold.beta must be positive")


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load and validate a YAML configuration file."""
    cfg_path = Path(path).expanduser()
    if not cfg_path.exists():
        cfg_path = resolve_path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    cfg = _read_yaml(cfg_path)
    validate_config(cfg)
    return cfg
