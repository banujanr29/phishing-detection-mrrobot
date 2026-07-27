#!/usr/bin/env python3
"""Freeze Email Corpus v1 partitions from approved Notebook 04 assignment."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from email_pipeline.partition_freeze import PartitionFreezeError, freeze_email_partition_v1


def main() -> None:
    try:
        summary = freeze_email_partition_v1(ROOT, write_outputs=True)
    except PartitionFreezeError as exc:
        print("PARTITION_V1_FREEZE_BLOCKED")
        print(exc)
        raise SystemExit(1) from exc

    print(summary["status"])
    print("partition_version:", summary["partition_version"])
    print("partitions_sha256:", summary["artifact_hashes"]["partitions_sha256"])
    print("train_rows:", summary["partition_counts"]["TRAIN"])
    print("validation_rows:", summary["partition_counts"]["VALIDATION"])
    print("test_rows:", summary["partition_counts"]["TEST"])


if __name__ == "__main__":
    main()
