#!/usr/bin/env python3
"""Freeze Email Corpus v1 from approved Notebook 03 membership."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from email_pipeline.corpus_freeze import CorpusFreezeError, freeze_email_corpus_v1


def main() -> None:
    try:
        summary = freeze_email_corpus_v1(ROOT, write_outputs=True)
    except CorpusFreezeError as exc:
        print("CORPUS_V1_FREEZE_BLOCKED")
        print(exc)
        raise SystemExit(1) from exc

    print(summary["status"])
    print("corpus_path:", summary["corpus_path"])
    print("corpus_sha256:", summary["corpus_sha256"])
    print("record_count:", summary["record_count"])
    print("positive_count:", summary["positive_count"])
    print("negative_count:", summary["negative_count"])


if __name__ == "__main__":
    main()
