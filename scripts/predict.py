#!/usr/bin/env python
"""Score a CSV file of new process measurements with a trained model."""

from __future__ import annotations

import argparse

import pandas as pd

from faultdet.config import resolve_path
from faultdet.model import ModelBundle
from faultdet.utils import configure_logging, ensure_dir, get_logger

logger = get_logger("predict")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/model.joblib", help="Path to model.joblib.")
    parser.add_argument("--input", required=True, help="CSV file with the sensor columns.")
    parser.add_argument("--output", default="reports/predictions.csv", help="Output CSV path.")
    parser.add_argument("--id-column", default=None, help="Optional identifier column to keep.")
    parser.add_argument(
        "--threshold", type=float, default=None, help="Override the stored threshold."
    )
    args = parser.parse_args()

    configure_logging()
    bundle = ModelBundle.load(resolve_path(args.model))
    data = pd.read_csv(resolve_path(args.input))

    proba = bundle.predict_proba(data)
    threshold = bundle.threshold if args.threshold is None else args.threshold
    result = pd.DataFrame(
        {"proba_fault": proba, "prediction": (proba >= threshold).astype(int)}, index=data.index
    )
    if args.id_column:
        result.insert(0, args.id_column, data[args.id_column])

    output = resolve_path(args.output)
    ensure_dir(output.parent)
    result.to_csv(output, index_label="row")
    logger.info(
        "%d rows scored, %d flagged as faults (threshold %.4f) -> %s",
        len(result),
        int(result["prediction"].sum()),
        threshold,
        output,
    )


if __name__ == "__main__":
    main()
