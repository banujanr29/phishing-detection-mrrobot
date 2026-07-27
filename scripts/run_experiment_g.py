"""CLI for Experiment G — bounded replay memory on DeepURLBench."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.adaptive.ddap import DDAPConfig
from src.ml.experiment_f_freeze import FROZEN_PARQUET
from src.ml.experiment_g import (
    DEFAULT_G_PROTOCOL,
    EXPERIMENT_G_DEV_DIR,
    EXPERIMENT_G_FULL_DIR,
    G_DEV_MAX_ROWS,
    run_experiment_g,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("experiment_g")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment G — bounded replay memory")
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--full", action="store_true", help="Run full confirmatory G on all 50,241 rows")
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke run in temp directory")
    parser.add_argument("--configure-only", action="store_true", help="Write config without streaming")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit stream rows (debug)")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.full:
        report_dir = args.report_dir or EXPERIMENT_G_FULL_DIR
        max_rows = args.max_rows  # None = full stream
        stage = "full"
        protocol = replace(DEFAULT_G_PROTOCOL, experiment="G_replay_memory_full", g_dev_max_rows=50241)
    else:
        report_dir = args.report_dir or EXPERIMENT_G_DEV_DIR
        max_rows = args.max_rows if args.max_rows is not None else G_DEV_MAX_ROWS
        stage = "dev"
        protocol = DEFAULT_G_PROTOCOL

    if args.configure_only:
        run_experiment_g(report_dir=report_dir, protocol=protocol, stage=stage, max_stream_rows=max_rows, execute_stream=False)
        logger.info("Configuration written to %s", report_dir)
        return

    if not FROZEN_PARQUET.exists():
        raise SystemExit(f"Frozen stream missing: {FROZEN_PARQUET}")

    if args.smoke:
        smoke_config = DDAPConfig(rwr_window_size=100, recent_holdout_size=50, stability_f1_tolerance=0.004945)
        with tempfile.TemporaryDirectory(prefix="exp_g_smoke_") as tmp:
            out = Path(tmp)
            logger.info("Smoke test | H=50 W=100 | 600 rows")
            summary = run_experiment_g(
                report_dir=out,
                ddap_config=smoke_config,
                max_stream_rows=600,
                stage="dev",
            )
            logger.info(
                "Smoke OK | evaluations=%s promotions=%s",
                summary["activity"]["n_evaluations"],
                summary["activity"]["n_promotions"],
            )
        return

    label = "FULL Experiment G" if args.full else "G-dev"
    logger.info("Starting %s | report_dir=%s | max_rows=%s", label, report_dir, max_rows or "ALL")
    summary = run_experiment_g(
        report_dir=report_dir,
        protocol=protocol,
        max_stream_rows=max_rows,
        stage=stage,
    )
    analysis = summary.get("analysis", {})
    logger.info(
        "%s complete | evaluations=%s elapsed=%.1fs | verdict=%s",
        label,
        summary["activity"]["n_evaluations"],
        summary["elapsed_seconds"],
        analysis.get("replay_hypothesis_verdict", analysis.get("verdict_classification")),
    )


if __name__ == "__main__":
    main()
