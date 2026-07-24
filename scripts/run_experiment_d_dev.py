"""Run Experiment D-dev — Recent-Window Retraining (RWR).

Writes isolated outputs under ``reports/experiment_d/dev/``.
Does NOT overwrite Experiment A (``reports/nb09``), B, or C artefacts.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.experiment_d import (  # noqa: E402
    EXPERIMENT_D_DEV_DIR,
    RWR_W_DEV,
    SAMPLES_PER_TIER_DEV,
    run_experiment_d_dev,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("experiment_d_dev")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment D-dev (RWR)")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=EXPERIMENT_D_DEV_DIR,
        help="Output directory (default: reports/experiment_d/dev)",
    )
    parser.add_argument(
        "--rwr-window",
        type=int,
        default=RWR_W_DEV,
        help="RWR window size W (default: 10000)",
    )
    parser.add_argument(
        "--samples-per-tier",
        type=int,
        default=SAMPLES_PER_TIER_DEV,
        help="Stream samples per tier (default: 10000)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny smoke run (500/tier) into a temp directory",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="exp_d_smoke_") as tmp:
            out = Path(tmp)
            logger.info("Smoke test | samples_per_tier=500 | out=%s", out)
            summary = run_experiment_d_dev(
                report_dir=out,
                rwr_window_size=500,
                samples_per_tier=500,
            )
            logger.info(
                "Smoke OK | cycles=%s retrains=%s",
                summary["activity"]["n_cycles"],
                summary["activity"]["n_retrains"],
            )
        return

    logger.info(
        "Experiment D-dev | W=%d | %d samples/tier | out=%s",
        args.rwr_window,
        args.samples_per_tier,
        args.report_dir,
    )
    summary = run_experiment_d_dev(
        report_dir=args.report_dir,
        rwr_window_size=args.rwr_window,
        samples_per_tier=args.samples_per_tier,
    )
    logger.info(
        "D-dev complete | elapsed=%.1fs | cycles=%d | retrains=%d | promotions=%d",
        summary["elapsed_seconds"],
        summary["activity"]["n_cycles"],
        summary["activity"]["n_retrains"],
        summary["activity"]["n_promotions"],
    )
    logger.info("Report: %s", summary["report_dir"])


if __name__ == "__main__":
    main()
