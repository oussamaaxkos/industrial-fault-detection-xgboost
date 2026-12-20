#!/usr/bin/env python
"""Run the rolling-origin comparison for several configurations and rank all the variants.

Each configuration file describes a variant of the pipeline (number of selected sensors, drift
filter, ...). Every configuration is evaluated with the same chronological protocol, and the
results are gathered in a single table written to <output_dir>.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from faultdet.backtest import format_experiments_table, run_experiments, write_experiments
from faultdet.config import load_config
from faultdet.model import SUPPORTED_MODELS
from faultdet.utils import configure_logging, get_logger

logger = get_logger("run_experiments")

DEFAULT_CONFIGS = [
    "configs/config.yaml",
    "configs/secom_no_selection.yaml",
    "configs/secom_top_k_20.yaml",
    "configs/secom_top_k_80.yaml",
    "configs/secom_drift.yaml",
    "configs/secom_drift_strict.yaml",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs", nargs="+", default=DEFAULT_CONFIGS, help="Configuration files to compare."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=["xgboost", "random_forest", "ensemble"],
        help="Model types evaluated for every configuration.",
    )
    parser.add_argument("--n-folds", type=int, default=None, help="Number of test blocks.")
    parser.add_argument("--output-dir", default="reports/experiments", help="Output folder.")
    args = parser.parse_args()

    configure_logging()
    named = [(Path(path).stem, load_config(path)) for path in args.configs]
    result = run_experiments(named, model_types=args.models, n_folds=args.n_folds)
    directory = write_experiments(result, args.output_dir)

    print()
    print(format_experiments_table(result))
    print()
    logger.info("Experiments written to %s", directory)


if __name__ == "__main__":
    main()
