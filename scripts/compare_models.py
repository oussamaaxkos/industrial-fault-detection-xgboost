#!/usr/bin/env python
"""Compare several model types with a rolling-origin (expanding window) evaluation.

Every model is trained on the past and tested on the following time block, several times.
The out-of-time predictions are pooled so that the comparison relies on many more faults than
a single test set. The results are written to <output_dir> (CSV, JSON and a Markdown table).
"""

from __future__ import annotations

import argparse

from faultdet.backtest import format_markdown_table, run_backtest, write_comparison
from faultdet.config import load_config
from faultdet.model import SUPPORTED_MODELS
from faultdet.utils import configure_logging, get_logger

logger = get_logger("compare_models")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml", help="Path to the YAML config.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=None,
        help="Model types to compare (default: backtest.models from the config).",
    )
    parser.add_argument("--n-folds", type=int, default=None, help="Number of test blocks.")
    parser.add_argument(
        "--initial-fraction",
        type=float,
        default=None,
        help="Share of the oldest rows in the first training window.",
    )
    parser.add_argument("--output-dir", default=None, help="Output folder for the comparison.")
    args = parser.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    result = run_backtest(
        cfg,
        model_types=args.models,
        n_folds=args.n_folds,
        initial_fraction=args.initial_fraction,
    )
    default_dir = (cfg.get("backtest") or {}).get("output_dir", "reports/comparison")
    output_dir = args.output_dir or default_dir
    directory = write_comparison(result, output_dir)

    print()
    print(format_markdown_table(result))
    print()
    logger.info("Comparison written to %s", directory)


if __name__ == "__main__":
    main()
