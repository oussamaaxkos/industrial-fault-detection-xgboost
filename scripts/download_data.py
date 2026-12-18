#!/usr/bin/env python
"""Download the SECOM dataset from the UCI Machine Learning Repository."""

from __future__ import annotations

import argparse

from faultdet.config import load_config
from faultdet.data import download_secom
from faultdet.utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml", help="Path to the YAML config.")
    parser.add_argument("--force", action="store_true", help="Download again even if present.")
    args = parser.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    download_secom(cfg["data"]["raw_dir"], cfg["data"]["secom"]["url"], force=args.force)


if __name__ == "__main__":
    main()
