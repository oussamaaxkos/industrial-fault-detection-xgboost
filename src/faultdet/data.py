"""Dataset acquisition, loading, profiling and splitting."""

from __future__ import annotations

import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from urllib.error import URLError

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from faultdet.config import resolve_path
from faultdet.utils import ensure_dir, get_logger

logger = get_logger(__name__)

SECOM_FILES = ("secom.data", "secom_labels.data")
SECOM_TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"


@dataclass
class Dataset:
    """Features, binary target (1 = fault) and optional acquisition timestamps."""

    X: pd.DataFrame
    y: pd.Series
    timestamps: pd.Series | None = None


@dataclass
class Split:
    X: pd.DataFrame
    y: pd.Series


@dataclass
class Splits:
    train: Split
    val: Split
    test: Split

    def items(self) -> Iterator[tuple[str, Split]]:
        yield "train", self.train
        yield "val", self.val
        yield "test", self.test


# --------------------------------------------------------------------------- #
# Acquisition
# --------------------------------------------------------------------------- #
def download_secom(raw_dir: str | Path, url: str, force: bool = False) -> Path:
    """Download the SECOM archive from the UCI repository and extract the two data files."""
    target_dir = ensure_dir(resolve_path(raw_dir))

    if not force and all((target_dir / name).exists() for name in SECOM_FILES):
        logger.info("SECOM files already present in %s", target_dir)
        return target_dir

    if not url.lower().startswith("https://"):
        raise ValueError("Only HTTPS URLs are accepted for the dataset download.")

    archive_path = target_dir / "secom.zip"
    logger.info("Downloading SECOM dataset from %s", url)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(archive_path, "wb") as out:
            shutil.copyfileobj(response, out)
        with zipfile.ZipFile(archive_path) as archive:
            members = {Path(name).name: name for name in archive.namelist()}
            for name in SECOM_FILES:
                if name not in members:
                    raise RuntimeError(f"{name} not found in the downloaded archive.")
                with archive.open(members[name]) as src, open(target_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    except (URLError, OSError, zipfile.BadZipFile) as exc:
        raise RuntimeError(
            "Unable to download or extract the SECOM dataset. Download secom.zip manually "
            f"from the UCI repository ({url}) and extract {SECOM_FILES[0]} and "
            f"{SECOM_FILES[1]} into {target_dir}."
        ) from exc

    logger.info("SECOM dataset extracted to %s", target_dir)
    return target_dir


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_secom(
    raw_dir: str | Path,
    features_file: str = SECOM_FILES[0],
    labels_file: str = SECOM_FILES[1],
) -> Dataset:
    """Load the SECOM semiconductor manufacturing dataset.

    The labels file holds one line per wafer lot: the class (-1 = pass, 1 = fail)
    followed by a quoted timestamp. The target is returned as 0 (pass) / 1 (fail).
    """
    directory = resolve_path(raw_dir)
    features_path, labels_path = directory / features_file, directory / labels_file
    for path in (features_path, labels_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python scripts/download_data.py` first."
            )

    X = pd.read_csv(features_path, sep=r"\s+", header=None, na_values=["NaN"])
    X.columns = [f"sensor_{i:03d}" for i in range(X.shape[1])]

    labels: list[int] = []
    stamps: list[str] = []
    with open(labels_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            label, _, stamp = line.partition(" ")
            labels.append(int(label))
            stamps.append(stamp.strip().strip('"'))

    if len(labels) != len(X):
        raise ValueError(
            f"Row count mismatch: {len(X)} feature rows but {len(labels)} labels."
        )

    y = pd.Series(labels, name="target").map({-1: 0, 1: 1})
    if y.isna().any():
        raise ValueError("Unexpected class values in the SECOM labels file (expected -1 or 1).")
    y = y.astype(int)

    timestamps = pd.to_datetime(
        pd.Series(stamps, name="timestamp"), format=SECOM_TIMESTAMP_FORMAT, errors="coerce"
    )
    logger.info("Loaded SECOM: %d samples, %d sensors", X.shape[0], X.shape[1])
    return Dataset(X=X, y=y, timestamps=timestamps)


def load_custom_csv(
    path: str | Path,
    target: str,
    timestamp: str | None = None,
    positive_label: Any = 1,
    drop_columns: list[str] | None = None,
) -> Dataset:
    """Load an arbitrary CSV file of process measurements with a binary fault target."""
    df = pd.read_csv(resolve_path(path))
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in {path}.")

    df = df[df[target].notna()].reset_index(drop=True)
    y = (df[target] == positive_label).astype(int).rename("target")

    timestamps = None
    if timestamp:
        if timestamp not in df.columns:
            raise KeyError(f"Timestamp column '{timestamp}' not found in {path}.")
        timestamps = pd.to_datetime(df[timestamp], errors="coerce").rename("timestamp")

    excluded = {target, *(drop_columns or [])}
    if timestamp:
        excluded.add(timestamp)
    X = df.drop(columns=[c for c in excluded if c in df.columns])

    bool_cols = list(X.select_dtypes(include="bool").columns)
    if bool_cols:
        X = X.astype({c: int for c in bool_cols})

    non_numeric = list(X.select_dtypes(exclude="number").columns)
    if non_numeric:
        logger.warning("Dropping %d non-numeric column(s): %s", len(non_numeric), non_numeric[:10])
        X = X.drop(columns=non_numeric)

    # XGBoost rejects feature names containing these characters.
    X.columns = [re.sub(r"[\[\]<>]", "_", str(c)) for c in X.columns]
    if X.columns.duplicated().any():
        raise ValueError("Duplicate feature names after sanitising column names.")

    X = X.replace([np.inf, -np.inf], np.nan)
    logger.info("Loaded custom dataset: %d samples, %d features", X.shape[0], X.shape[1])
    return Dataset(X=X, y=y, timestamps=timestamps)


def load_dataset(cfg: dict[str, Any]) -> Dataset:
    """Load the dataset selected in the configuration."""
    data_cfg = cfg["data"]
    name = data_cfg["dataset"]
    if name == "secom":
        secom = data_cfg["secom"]
        return load_secom(data_cfg["raw_dir"], secom["features_file"], secom["labels_file"])
    if name == "custom":
        custom = data_cfg["custom"]
        return load_custom_csv(
            custom["path"],
            target=custom["target"],
            timestamp=custom.get("timestamp"),
            positive_label=custom.get("positive_label", 1),
            drop_columns=custom.get("drop_columns"),
        )
    raise ValueError(f"Unknown dataset '{name}'.")


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #
def profile_dataset(dataset: Dataset, max_missing_ratio: float) -> dict[str, Any]:
    """Summarise size, class balance and data quality of a dataset."""
    X, y = dataset.X, dataset.y
    missing_ratio = X.isna().mean()
    profile: dict[str, Any] = {
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_faults": int(y.sum()),
        "fault_rate": float(y.mean()),
        "overall_missing_ratio": float(X.isna().to_numpy().mean()),
        "n_features_above_missing_threshold": int((missing_ratio > max_missing_ratio).sum()),
        "n_constant_features": int((X.nunique(dropna=True) <= 1).sum()),
    }
    if dataset.timestamps is not None:
        valid = dataset.timestamps.dropna()
        if len(valid):
            profile["time_range"] = {"start": str(valid.min()), "end": str(valid.max())}
    return profile


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def _check_two_classes(name: str, y: pd.Series) -> None:
    if y.nunique() < 2:
        raise ValueError(
            f"The {name} split contains a single class. Use split.strategy: stratified, "
            "change the split sizes or provide more data."
        )


def split_dataset(
    dataset: Dataset,
    strategy: str,
    val_size: float,
    test_size: float,
    seed: int = 42,
) -> Splits:
    """Split a dataset into train, validation and test sets.

    - temporal: rows are ordered by timestamp (or kept in file order when no timestamp
      is available); the oldest rows form the training set and the most recent rows
      form the test set. This mimics deployment and avoids look-ahead leakage.
    - stratified: random split preserving the fault rate in every subset.
    Original row indices are preserved to allow traceability of predictions.
    """
    X, y = dataset.X, dataset.y

    if strategy == "temporal":
        n = len(X)
        if dataset.timestamps is not None:
            order = np.argsort(dataset.timestamps.to_numpy(), kind="stable")
        else:
            order = np.arange(n)
        X, y = X.iloc[order], y.iloc[order]

        n_test = int(round(n * test_size))
        n_val = int(round(n * val_size))
        n_train = n - n_val - n_test
        if min(n_train, n_val, n_test) < 1:
            raise ValueError("Dataset too small for the requested split sizes.")

        train = Split(X.iloc[:n_train], y.iloc[:n_train])
        val = Split(X.iloc[n_train : n_train + n_val], y.iloc[n_train : n_train + n_val])
        test = Split(X.iloc[n_train + n_val :], y.iloc[n_train + n_val :])

    elif strategy == "stratified":
        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_tmp, y_tmp, test_size=val_size / (1.0 - test_size), stratify=y_tmp, random_state=seed
        )
        train, val, test = Split(X_train, y_train), Split(X_val, y_val), Split(X_test, y_test)

    else:
        raise ValueError(f"Unknown split strategy '{strategy}'.")

    splits = Splits(train=train, val=val, test=test)
    for name, part in splits.items():
        _check_two_classes(name, part.y)
    return splits
