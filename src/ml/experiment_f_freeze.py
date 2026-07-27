"""Freeze DeepURLBench stream for Experiment F (internal overlap removal)."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.feature_engineering.utils import normalize_url
from src.ml.constants import (
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    VALIDATION_CSV_PATH,
)
from src.ml.nb09_experiment import STREAM_DIR, TIER_ORDER, load_tier_stream

logger = logging.getLogger(__name__)

EXTERNAL_DIR = PROJECT_ROOT / "data" / "external" / "deepurlbench"
SOURCE_PARQUET = EXTERNAL_DIR / "deepurlbench_external_50k.parquet"
SOURCE_METADATA = EXTERNAL_DIR / "deepurlbench_external_50k_metadata.json"
FROZEN_PARQUET = EXTERNAL_DIR / "deepurlbench_external_frozen.parquet"
FROZEN_METADATA = EXTERNAL_DIR / "deepurlbench_external_frozen_metadata.json"
PHIUSIIL_RAW = PROJECT_ROOT / "datasets" / "raw" / "urls" / "PhiUSIIL_Phishing_URL_Dataset.csv"

ORDERING_RULE = "first_seen ascending, then source_row_index ascending (original slice order)"
TIEBREAK_RULE = (
    "source_row_index from the pre-clean audited parquet row order; "
    "does not use label, prediction, confidence, difficulty, FE vector, or phishing status"
)


def _load_internal_url_sets() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    raw: dict[str, set[str]] = {}
    for name, path in (
        ("train", TRAIN_CSV_PATH),
        ("validation", VALIDATION_CSV_PATH),
        ("test", TEST_CSV_PATH),
    ):
        raw[name] = set(pd.read_csv(path, usecols=["url"])["url"].astype(str))
    normalized = {name: {normalize_url(u) for u in urls} for name, urls in raw.items()}
    return raw, normalized


def _load_phiusiil_sets() -> tuple[set[str], set[str]]:
    urls: set[str] = set()
    if PHIUSIIL_RAW.exists():
        urls.update(pd.read_csv(PHIUSIIL_RAW, usecols=["URL"])["URL"].astype(str).tolist())
    for tier in TIER_ORDER:
        path = STREAM_DIR / f"{tier}_stream.csv"
        if path.exists():
            urls.update(load_tier_stream(tier)["url"].astype(str).tolist())
    return urls, {normalize_url(u) for u in urls}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_external_stream(
    *,
    source_parquet: Path = SOURCE_PARQUET,
    output_parquet: Path = FROZEN_PARQUET,
    output_metadata: Path = FROZEN_METADATA,
) -> dict[str, Any]:
    """Remove internal train/val/test overlaps (raw or normalized) and freeze stream."""
    if not source_parquet.exists():
        raise FileNotFoundError(f"Missing source slice: {source_parquet}")

    frame = pd.read_parquet(source_parquet)
    frame = frame.reset_index(drop=True)
    frame["source_row_index"] = frame.index.astype(int)
    pre_rows = len(frame)

    raw_sets, norm_sets = _load_internal_url_sets()
    any_raw = raw_sets["train"] | raw_sets["validation"] | raw_sets["test"]
    any_norm = norm_sets["train"] | norm_sets["validation"] | norm_sets["test"]

    urls = frame["url"].astype(str)
    normalized = urls.map(normalize_url)
    raw_overlap_mask = urls.isin(any_raw)
    norm_overlap_mask = normalized.isin(any_norm)
    remove_mask = raw_overlap_mask | norm_overlap_mask

    removed_raw_only = int((raw_overlap_mask & ~norm_overlap_mask).sum())
    removed_norm_only = int((norm_overlap_mask & ~raw_overlap_mask).sum())
    removed_both = int((raw_overlap_mask & norm_overlap_mask).sum())
    unique_removed = int(remove_mask.sum())

    cleaned = frame.loc[~remove_mask].copy()
    cleaned["first_seen"] = pd.to_datetime(cleaned["first_seen"])
    cleaned = cleaned.sort_values(["first_seen", "source_row_index"], kind="mergesort").reset_index(drop=True)
    cleaned["stream_index"] = cleaned.index.astype(int)

    phiusiil_raw, phiusiil_norm = _load_phiusiil_sets()
    cleaned["phiusiil_raw_overlap"] = cleaned["url"].astype(str).isin(phiusiil_raw)
    cleaned["phiusiil_normalized_overlap"] = cleaned["url"].astype(str).map(normalize_url).isin(phiusiil_norm)

    # Post-clean overlap verification
    cu = cleaned["url"].astype(str)
    cn = cu.map(normalize_url)
    post_raw = int(cu.isin(any_raw).sum())
    post_norm = int(cn.isin(any_norm).sum())

    export = cleaned[["url", "first_seen", "label", "source_row_index", "stream_index", "phiusiil_raw_overlap", "phiusiil_normalized_overlap"]]
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    export.to_parquet(output_parquet, index=False)
    parquet_hash = _sha256_file(output_parquet)

    source_meta = {}
    if SOURCE_METADATA.exists():
        source_meta = json.loads(SOURCE_METADATA.read_text(encoding="utf-8"))

    meta: dict[str, Any] = {
        "source_dataset": "DeepInstinct/DeepURLBench",
        "source_url": "https://huggingface.co/datasets/DeepInstinct/DeepURLBench",
        "source_slice_parquet": str(source_parquet.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "source_slice_metadata": source_meta,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_temporal_range": source_meta.get("selected_temporal_range"),
        "final_temporal_range": {
            "start": cleaned["first_seen"].min().isoformat(sep=" "),
            "end": cleaned["first_seen"].max().isoformat(sep=" "),
        },
        "pre_clean_rows": pre_rows,
        "removed_raw_overlap_rows": int(raw_overlap_mask.sum()),
        "removed_normalized_overlap_rows": int(norm_overlap_mask.sum()),
        "removed_raw_only": removed_raw_only,
        "removed_normalized_only": removed_norm_only,
        "removed_both_raw_and_normalized": removed_both,
        "unique_rows_removed": unique_removed,
        "final_rows": len(cleaned),
        "benign_count": int((cleaned["label"] == 0).sum()),
        "phishing_count": int((cleaned["label"] == 1).sum()),
        "prevalence": float(cleaned["label"].mean()),
        "chronological_ordering_rule": ORDERING_RULE,
        "tie_break_rule": TIEBREAK_RULE,
        "post_clean_raw_internal_overlap": post_raw,
        "post_clean_normalized_internal_overlap": post_norm,
        "phiusiil_raw_overlap_rows": int(cleaned["phiusiil_raw_overlap"].sum()),
        "phiusiil_normalized_overlap_rows": int(cleaned["phiusiil_normalized_overlap"].sum()),
        "fe_v2_audit_summary": source_meta.get("fe_v2_statistics", source_meta.get("overlap_statistics")),
        "parquet_sha256": parquet_hash,
        "columns": list(export.columns),
        "leakage_policy": "Remove row if raw URL OR normalize_url(URL) overlaps train|validation|test",
        "fe_vector_collisions_not_removed": True,
        "phiusiil_overlap_not_removed": True,
    }
    output_metadata.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    logger.info(
        "Frozen stream: %d -> %d rows (removed %d), sha256=%s",
        pre_rows,
        len(cleaned),
        unique_removed,
        parquet_hash[:16],
    )
    return meta


__all__ = [
    "FROZEN_METADATA",
    "FROZEN_PARQUET",
    "freeze_external_stream",
]
