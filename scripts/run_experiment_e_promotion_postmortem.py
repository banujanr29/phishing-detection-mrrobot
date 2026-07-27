#!/usr/bin/env python3
"""Generate Experiment E-dev promotion post-mortem artefacts (analysis only)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.experiment_e_promotion_postmortem import run_promotion_postmortem

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> None:
    result = run_promotion_postmortem(run_bootstrap_rescore=True)
    print(json.dumps({k: v for k, v in result.items() if k != "prevalence_corr"}, indent=2))


if __name__ == "__main__":
    import json

    main()
