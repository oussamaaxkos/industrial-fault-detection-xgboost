#!/usr/bin/env python
"""Generate a synthetic industrial dataset for smoke tests (no download required)."""

from __future__ import annotations

import argparse

from faultdet.config import resolve_path
from faultdet.synthetic import make_synthetic_process_data
from faultdet.utils import configure_logging, ensure_dir, get_logger

logger = get_logger("generate_synthetic")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/raw/synthetic_process.csv")
    parser.add_argument("--n-samples", type=int, default=1500)
    parser.add_argument("--n-features", type=int, default=60)
    parser.add_argument("--fault-rate", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_logging()
    df = make_synthetic_process_data(
        n_samples=args.n_samples,
        n_features=args.n_features,
        fault_rate=args.fault_rate,
        seed=args.seed,
    )
    output = resolve_path(args.output)
    ensure_dir(output.parent)
    df.to_csv(output, index=False)
    logger.info("Synthetic dataset written to %s (%d rows)", output, len(df))


if __name__ == "__main__":
    main()
