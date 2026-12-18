#!/usr/bin/env python
"""Train the XGBoost fault detection model and write the reports."""

from __future__ import annotations

import argparse

from faultdet.config import load_config
from faultdet.pipeline import run_training
from faultdet.utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml", help="Path to the YAML config.")
    parser.add_argument(
        "--no-tuning", action="store_true", help="Skip the hyperparameter search (faster)."
    )
    args = parser.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    if args.no_tuning:
        cfg["tuning"]["enabled"] = False
    run_training(cfg)


if __name__ == "__main__":
    main()
