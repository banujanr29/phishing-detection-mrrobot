"""CLI: explain NB09 candidate rejections (analysis only; protocol unchanged)."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from src.ml.nb09_rejection_analysis import OUT_DIR, run_rejection_analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyse why NB09 adaptive candidates were rejected"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(OUT_DIR),
        help="Output directory (default: reports/nb09/rejection_analysis)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    result = run_rejection_analysis(out_dir=args.out_dir)
    print("NB09_REJECTION_ANALYSIS_OK")
    print(json.dumps(result["summary"]["interpretation"], indent=2))
    print(f"n_events={result['n_events']}")
    print(f"mean_delta_f1={result['summary']['average_delta_f1']:.6f}")
    print(f"out_dir={result['out_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
