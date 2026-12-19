#!/usr/bin/env python
"""Train a fault detection model and write the reports."""

from __future__ import annotations

import argparse

from faultdet.config import load_config
from faultdet.model import SUPPORTED_MODELS
from faultdet.pipeline import run_training
from faultdet.utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml", help="Path to the YAML config.")
    parser.add_argument(
        "--model-type",
        choices=SUPPORTED_MODELS,
        default=None,
        help="Model to train (overrides model.type). Outputs go to <models_dir>/<type> "
        "and <reports_dir>/<type> so that several models can be compared.",
    )
    parser.add_argument(
        "--no-tuning", action="store_true", help="Skip the hyperparameter search (faster)."
    )
    args = parser.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    if args.model_type:
        cfg["model"]["type"] = args.model_type
        for key in ("models_dir", "reports_dir"):
            cfg["output"][key] = f"{cfg['output'][key]}/{args.model_type}"
    if args.no_tuning:
        cfg["tuning"]["enabled"] = False
    run_training(cfg)


if __name__ == "__main__":
    main()
