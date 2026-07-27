"""Stage 1: Freeze DeepURLBench stream for Experiment F."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.experiment_f import DEFAULT_F_PROTOCOL, EXPERIMENT_F_DIR, write_preregistration
from src.ml.experiment_f_freeze import FROZEN_METADATA, FROZEN_PARQUET, freeze_external_stream
from src.ml.nb09_experiment import _dump_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("experiment_f_freeze")


def main() -> None:
    logger.info("Stage 1: Freezing DeepURLBench external stream")
    meta = freeze_external_stream()
    EXPERIMENT_F_DIR.mkdir(parents=True, exist_ok=True)
    write_preregistration(EXPERIMENT_F_DIR, DEFAULT_F_PROTOCOL)
    _dump_json(EXPERIMENT_F_DIR / "frozen_stream_summary.json", meta)

    logger.info("Frozen parquet: %s", FROZEN_PARQUET)
    logger.info("Rows: %d -> %d (removed %d)", meta["pre_clean_rows"], meta["final_rows"], meta["unique_rows_removed"])
    logger.info("SHA-256: %s", meta["parquet_sha256"])
    logger.info("Post-clean raw overlap: %d", meta["post_clean_raw_internal_overlap"])
    logger.info("Post-clean normalized overlap: %d", meta["post_clean_normalized_internal_overlap"])
    logger.info("PhiUSIIL raw/normalized overlap: %d / %d", meta["phiusiil_raw_overlap_rows"], meta["phiusiil_normalized_overlap_rows"])
    logger.info("Preregistration: %s", EXPERIMENT_F_DIR / "preregistration.md")


if __name__ == "__main__":
    main()
