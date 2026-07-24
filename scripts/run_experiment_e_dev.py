"""CLI for Experiment E-dev (DDAP)."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.adaptive.ddap import DDAPConfig
from src.ml.experiment_e import DEFAULT_E_PROTOCOL, EXPERIMENT_E_DEV_DIR, run_experiment_e_dev

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("experiment_e_dev")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment E-dev (DDAP)")
    parser.add_argument("--report-dir", type=Path, default=EXPERIMENT_E_DEV_DIR)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny smoke run into a temp directory",
    )
    parser.add_argument(
        "--configure-only",
        action="store_true",
        help="Write configuration.json without streaming",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.configure_only:
        run_experiment_e_dev(report_dir=args.report_dir, execute_stream=False)
        logger.info("Configuration written to %s", args.report_dir)
        return

    if args.smoke:
        smoke_config = DDAPConfig(
            rwr_window_size=100,
            recent_holdout_size=50,
            stability_f1_tolerance=DEFAULT_E_PROTOCOL.stability_f1_tolerance,
        )
        with tempfile.TemporaryDirectory(prefix="exp_e_smoke_") as tmp:
            out = Path(tmp)
            logger.info("Smoke test | H=50 W=100 | 250 samples/tier | out=%s", out)
            summary = run_experiment_e_dev(
                report_dir=out,
                ddap_config=smoke_config,
                samples_per_tier=250,
            )
            logger.info(
                "Smoke OK | evaluations=%s promotions=%s",
                summary["activity"]["n_ddap_evaluations"],
                summary["activity"]["n_promotions"],
            )
        return

    logger.info("Starting full Experiment E-dev (30k stream, H=500, W=10000)")
    summary = run_experiment_e_dev(report_dir=args.report_dir)
    logger.info(
        "E-dev complete | evaluations=%s promotions=%s elapsed=%.1fs",
        summary["activity"]["n_ddap_evaluations"],
        summary["activity"]["n_promotions"],
        summary["elapsed_seconds"],
    )


if __name__ == "__main__":
    main()
