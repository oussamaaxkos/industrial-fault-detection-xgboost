#!/usr/bin/env python
"""Evaluate a saved model on one split of the dataset."""

from __future__ import annotations

import argparse

from faultdet.config import load_config
from faultdet.pipeline import run_evaluation
from faultdet.utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml", help="Path to the YAML config.")
    parser.add_argument(
        "--model", default=None, help="Path to model.joblib (default: from the config)."
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    run_evaluation(cfg, model_path=args.model, split_name=args.split)


if __name__ == "__main__":
    main()
