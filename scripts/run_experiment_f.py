"""CLI for Experiment F — external DDAP validation on DeepURLBench."""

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
from src.ml.experiment_f import DEFAULT_F_PROTOCOL, EXPERIMENT_F_DIR, run_experiment_f
from src.ml.experiment_f_freeze import FROZEN_PARQUET

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("experiment_f")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment F — external DDAP validation")
    parser.add_argument("--report-dir", type=Path, default=EXPERIMENT_F_DIR)
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke run in temp directory")
    parser.add_argument("--configure-only", action="store_true", help="Write config without streaming")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit stream rows (debug)")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.configure_only:
        run_experiment_f(report_dir=args.report_dir, execute_stream=False)
        logger.info("Configuration written to %s", args.report_dir)
        return

    if not FROZEN_PARQUET.exists():
        raise SystemExit(f"Frozen stream missing: {FROZEN_PARQUET}. Run freeze_deepurlbench_experiment_f.py first.")

    if args.smoke:
        smoke_config = DDAPConfig(
            rwr_window_size=100,
            recent_holdout_size=50,
            stability_f1_tolerance=DEFAULT_F_PROTOCOL.stability_f1_tolerance,
        )
        with tempfile.TemporaryDirectory(prefix="exp_f_smoke_") as tmp:
            out = Path(tmp)
            logger.info("Smoke test | H=50 W=100 | 600 rows | out=%s", out)
            summary = run_experiment_f(
                report_dir=out,
                ddap_config=smoke_config,
                max_stream_rows=600,
            )
            logger.info(
                "Smoke OK | evaluations=%s promotions=%s leakage_invalid=%s",
                summary["activity"]["n_ddap_evaluations"],
                summary["activity"]["n_promotions"],
                summary["promotion_statistics"].get("n_invalid_leakage"),
            )
        return

    logger.info("Starting full Experiment F on frozen DeepURLBench stream")
    summary = run_experiment_f(report_dir=args.report_dir, max_stream_rows=args.max_rows)
    logger.info(
        "Experiment F complete | evaluations=%s promotions=%s elapsed=%.1fs | verdict=%s",
        summary["activity"]["n_ddap_evaluations"],
        summary["activity"]["n_promotions"],
        summary["elapsed_seconds"],
        summary.get("analysis", {}).get("verdict_classification"),
    )


if __name__ == "__main__":
    main()
