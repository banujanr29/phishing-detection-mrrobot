"""CLI for Experiment H — reduced baseline adaptation."""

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
from src.ml.experiment_f_freeze import FROZEN_PARQUET
from src.ml.experiment_h import DEFAULT_H_PROTOCOL, EXPERIMENT_H_DIR, run_experiment_h
from src.ml.experiment_h_baseline import build_reduced_baseline

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("experiment_h")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment H — reduced baseline adaptation")
    parser.add_argument("--report-dir", type=Path, default=EXPERIMENT_H_DIR)
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke run (600 rows)")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--baseline-only", action="store_true", help="Build reduced baseline only")
    parser.add_argument("--force-baseline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.baseline_only:
        manifest = build_reduced_baseline(force=args.force_baseline)
        logger.info("Reduced baseline frozen: %s rows, benign_cov=%.1f%%", manifest["total_rows"], manifest["benign_vector_coverage"] * 100)
        return

    if not FROZEN_PARQUET.exists():
        raise SystemExit(f"Frozen stream missing: {FROZEN_PARQUET}")

    if args.smoke:
        smoke_config = DDAPConfig(rwr_window_size=100, recent_holdout_size=50, stability_f1_tolerance=0.03)
        with tempfile.TemporaryDirectory(prefix="exp_h_smoke_") as tmp:
            out = Path(tmp)
            summary = run_experiment_h(
                report_dir=out,
                ddap_config=smoke_config,
                max_stream_rows=600,
            )
            logger.info("Smoke OK | evaluations=%s verdict=%s", summary["n_evaluations"], summary["analysis"]["verdict"])
        return

    max_rows = args.max_rows
    logger.info("Starting Experiment H full | report_dir=%s | max_rows=%s", args.report_dir, max_rows or "ALL")
    summary = run_experiment_h(
        report_dir=args.report_dir,
        protocol=DEFAULT_H_PROTOCOL,
        max_stream_rows=max_rows,
        force_baseline=args.force_baseline,
    )
    logger.info(
        "Experiment H complete | evaluations=%s elapsed=%.1fs | verdict=%s",
        summary["n_evaluations"],
        summary["elapsed_seconds"],
        summary["analysis"]["verdict"],
    )


if __name__ == "__main__":
    main()
