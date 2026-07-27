#!/usr/bin/env python3
"""Execute post-experiment mixed-distribution model evaluation (Notebook 14 pipeline)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.final_model_evaluation import run_full_evaluation


def main() -> None:
    result = run_full_evaluation()
    status = result["g_recovery"].get("status", "UNKNOWN")
    print(f"Evaluation complete. G recovery: {status}")


if __name__ == "__main__":
    main()
