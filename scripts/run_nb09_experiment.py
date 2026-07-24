"""CLI runner for Notebook 09 adaptive streaming experiment."""

from __future__ import annotations

import argparse
import logging
import sys

from src.ml.nb09_experiment import NB09_REPORT_DIR, run_nb09_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Notebook 09 adaptive experiment")
    parser.add_argument(
        "--max-samples-per-tier",
        type=int,
        default=None,
        help="Optional smoke-test cap per tier (default: full streams)",
    )
    parser.add_argument(
        "--eval-cadence",
        type=int,
        default=None,
        help="Verified samples between evaluations once window is full "
        "(default: WINDOW_SIZE=500)",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default=str(NB09_REPORT_DIR),
        help="Output directory (default: reports/nb09)",
    )
    parser.add_argument(
        "--resume-from-tier",
        type=str,
        default=None,
        choices=["easy", "medium", "hard"],
        help="Resume from this tier after warm-starting prior completed tiers",
    )
    parser.add_argument(
        "--enable-magg",
        action="store_true",
        help="Enable Experiment B Minimum Adaptive Growth Gate (default: off)",
    )
    parser.add_argument(
        "--min-adaptive-growth",
        type=int,
        default=None,
        help="MAGG growth threshold G (default: 2000). Only used with --enable-magg.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    kwargs: dict = {
        "report_dir": args.report_dir,
        "max_samples_per_tier": args.max_samples_per_tier,
        "resume_from_tier": args.resume_from_tier,
        "enable_magg": bool(args.enable_magg),
    }
    if args.eval_cadence is not None:
        kwargs["eval_cadence"] = args.eval_cadence
    if args.min_adaptive_growth is not None:
        kwargs["min_adaptive_growth_for_retrain"] = args.min_adaptive_growth

    payload = run_nb09_experiment(**kwargs)
    print("NB09_EXPERIMENT_OK")
    print(f"elapsed_s={payload['elapsed_seconds']:.1f}")
    print(f"report_dir={payload['report_dir']}")
    print(f"final_version={payload['validation']['final_model_version']}")
    print(f"enable_magg={payload['validation']['enable_magg']}")
    print(f"experiment_label={payload['validation']['experiment_label']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
