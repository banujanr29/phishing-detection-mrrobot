#!/usr/bin/env python3
"""Prepare DeepURLBench as a frozen external validation dataset for DDAP.

Acquisition uses Hugging Face parquet row-group reads over HTTP with column
pruning (``fsspec`` + ``pyarrow``). The full ~1.09 GB ``urls_without_dns.parquet``
file is NOT copied to the project tree.

Safety: URLs are treated as offline strings only — no HTTP/DNS resolution.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from io import BufferedReader
from pathlib import Path
from typing import Any, Iterator

import fsspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_url, get_hf_file_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import extract_features_batch
from src.feature_engineering.utils import normalize_url
from src.ml.constants import (
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT as ML_ROOT,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    VALIDATION_CSV_PATH,
)
from src.ml.nb09_experiment import STREAM_DIR, TIER_ORDER, load_tier_stream

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Frozen protocol constants
# ---------------------------------------------------------------------------
HF_REPO = "DeepInstinct/DeepURLBench"
HF_FILE = "urls_without_dns.parquet"
HF_DATASET_URL = "https://huggingface.co/datasets/DeepInstinct/DeepURLBench"
KEEP_LABELS = frozenset({"benign", "phishing"})
LABEL_MAP = {"benign": 0, "phishing": 1}
TARGET_ROWS = 50_000
# Defensible contiguous recent window (~50,399 benign+phishing rows before cleaning).
SLICE_START = datetime(2022, 12, 1, 0, 0, 0)
SLICE_END = datetime(2022, 12, 2, 23, 59, 59)
OVERLAP_STOP_FRACTION = 0.10  # stop if >10% pre-clean rows overlap train|val|test
CHUNK_SIZE = 5_000
PHIUSIIL_RAW = ML_ROOT / "datasets" / "raw" / "urls" / "PhiUSIIL_Phishing_URL_Dataset.csv"
OUTPUT_DIR = ML_ROOT / "data" / "external" / "deepurlbench"
REPORT_DIR = ML_ROOT / "reports" / "external_validation"
PARQUET_NAME = "deepurlbench_external_50k.parquet"
METADATA_NAME = "deepurlbench_external_50k_metadata.json"


class ByteCountReader(BufferedReader):
    """Wrap a binary stream and count bytes read (HTTP transfer proxy)."""

    def __init__(self, raw: BufferedReader) -> None:
        super().__init__(raw)
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        data = super().read(size)
        self.bytes_read += len(data)
        return data


@dataclass(frozen=True)
class SliceSpec:
    start: datetime
    end: datetime
    rationale: str


DEFAULT_SLICE = SliceSpec(
    start=SLICE_START,
    end=SLICE_END,
    rationale=(
        "After full-corpus temporal audit, 2022-12-01 through 2022-12-02 yields "
        f"~{TARGET_ROWS:,} benign+phishing rows in chronological order with both "
        "classes represented (late-2022, pre-2023 partial year). Selected by "
        "timestamp only — not model difficulty or performance."
    ),
)


def _parse_ts(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value
    text = str(value).strip().replace("Z", "")
    if not text:
        return None
    return datetime.fromisoformat(text)


def _hf_parquet_url() -> str:
    return hf_hub_url(HF_REPO, HF_FILE, repo_type="dataset")


def _open_parquet_file() -> tuple[pq.ParquetFile, ByteCountReader]:
    url = _hf_parquet_url()
    raw = fsspec.open(url, "rb").open()
    counter = ByteCountReader(raw)
    return pq.ParquetFile(counter), counter


def scan_corpus_statistics(*, counter: ByteCountReader | None = None) -> dict[str, Any]:
    """Pass 1: label inventory + temporal distribution (first_seen, label columns only)."""
    pf, byte_counter = _open_parquet_file()
    label_counts: Counter[str] = Counter()
    year_label: Counter[tuple[int, str]] = Counter()
    month_label: Counter[tuple[int, int, str]] = Counter()
    min_ts: datetime | None = None
    max_ts: datetime | None = None

    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg, columns=["first_seen", "label"])
        for ts_raw, lab in zip(
            table.column("first_seen").to_pylist(),
            table.column("label").to_pylist(),
        ):
            label_counts[str(lab)] += 1
            ts = _parse_ts(ts_raw)
            if ts is None:
                continue
            if min_ts is None or ts < min_ts:
                min_ts = ts
            if max_ts is None or ts > max_ts:
                max_ts = ts
            year_label[(ts.year, str(lab))] += 1
            month_label[(ts.year, ts.month, str(lab))] += 1
        logger.info("Temporal scan row group %d/%d", rg + 1, pf.num_row_groups)

    years = sorted({y for y, _ in year_label})
    year_rows = []
    for year in years:
        row = {"year": year}
        bp_total = 0
        for lab in sorted(label_counts):
            c = year_label.get((year, lab), 0)
            row[f"{lab}_count"] = c
            if lab in KEEP_LABELS:
                bp_total += c
        row["benign_phishing_total"] = bp_total
        phish = year_label.get((year, "phishing"), 0)
        row["phishing_prevalence"] = phish / bp_total if bp_total else None
        year_rows.append(row)

    month_rows = []
    for (year, month) in sorted({(y, m) for y, m, _ in month_label}):
        bp = sum(month_label.get((year, month, lab), 0) for lab in KEEP_LABELS)
        if bp == 0:
            continue
        b = month_label.get((year, month, "benign"), 0)
        p = month_label.get((year, month, "phishing"), 0)
        month_rows.append(
            {
                "year": year,
                "month": month,
                "benign_count": b,
                "phishing_count": p,
                "benign_phishing_total": bp,
                "phishing_prevalence": p / bp,
            }
        )

    return {
        "total_rows": pf.metadata.num_rows,
        "num_row_groups": pf.num_row_groups,
        "unique_labels": sorted(label_counts.keys()),
        "label_counts": dict(label_counts),
        "min_first_seen": min_ts.isoformat(sep=" ") if min_ts else None,
        "max_first_seen": max_ts.isoformat(sep=" ") if max_ts else None,
        "year_distribution": year_rows,
        "month_distribution_bp_only": month_rows,
        "bytes_transferred_pass1": byte_counter.bytes_read,
    }


def extract_temporal_slice(
    slice_spec: SliceSpec,
    *,
    counter: ByteCountReader | None = None,
) -> tuple[pd.DataFrame, int]:
    """Pass 2: extract url/first_seen/label rows within [start, end], benign+phishing only."""
    pf, byte_counter = _open_parquet_file()
    rows: list[dict[str, Any]] = []
    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg, columns=["url", "first_seen", "label"])
        for url, ts_raw, lab in zip(
            table.column("url").to_pylist(),
            table.column("first_seen").to_pylist(),
            table.column("label").to_pylist(),
        ):
            lab_s = str(lab)
            if lab_s not in KEEP_LABELS:
                continue
            ts = _parse_ts(ts_raw)
            if ts is None or ts < slice_spec.start or ts > slice_spec.end:
                continue
            rows.append({"url": str(url), "first_seen": ts, "label": LABEL_MAP[lab_s]})
        logger.info("Slice extract row group %d/%d (accumulated %d)", rg + 1, pf.num_row_groups, len(rows))

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, byte_counter.bytes_read
    frame = frame.sort_values("first_seen", kind="mergesort").reset_index(drop=True)
    return frame, byte_counter.bytes_read


def duplicate_audit(frame: pd.DataFrame) -> dict[str, Any]:
    urls = frame["url"].astype(str)
    labels = frame["label"].astype(int)
    exact_dup_urls = int(urls.duplicated(keep=False).sum())
    exact_dup_url_label = int(frame.duplicated(subset=["url", "label"], keep=False).sum())
    # Conflicting labels for same raw URL
    url_label_sets = frame.groupby("url")["label"].nunique()
    conflicting_urls = url_label_sets[url_label_sets > 1]
    conflicting_count = int(len(conflicting_urls))
    conflicting_rows = int(frame["url"].isin(conflicting_urls.index).sum())

    normalized = urls.map(normalize_url)
    norm_dup = int(normalized.duplicated(keep=False).sum())
    norm_label_sets = pd.DataFrame({"norm": normalized, "label": labels}).groupby("norm")["label"].nunique()
    norm_conflicts = norm_label_sets[norm_label_sets > 1]
    norm_conflict_urls = int(len(norm_conflicts))
    norm_conflict_rows = int(normalized.isin(norm_conflicts.index).sum())

    return {
        "rows": len(frame),
        "unique_raw_urls": int(urls.nunique()),
        "exact_duplicate_url_rows": exact_dup_urls,
        "exact_duplicate_url_label_rows": exact_dup_url_label,
        "urls_with_conflicting_labels": conflicting_count,
        "rows_with_conflicting_labels": conflicting_rows,
        "unique_normalized_urls": int(normalized.nunique()),
        "duplicate_normalized_url_rows": norm_dup,
        "normalized_urls_with_conflicting_labels": norm_conflict_urls,
        "rows_with_normalized_label_conflicts": norm_conflict_rows,
    }


def _load_url_sets() -> dict[str, set[str]]:
    sets: dict[str, set[str]] = {}
    for name, path in (
        ("train", TRAIN_CSV_PATH),
        ("validation", VALIDATION_CSV_PATH),
        ("test", TEST_CSV_PATH),
    ):
        sets[name] = set(pd.read_csv(path, usecols=["url"])["url"].astype(str))
    return sets


def _load_normalized_sets(raw_sets: dict[str, set[str]]) -> dict[str, set[str]]:
    return {name: {normalize_url(u) for u in urls} for name, urls in raw_sets.items()}


def _load_phiusiil_urls() -> set[str]:
    urls: set[str] = set()
    if PHIUSIIL_RAW.exists():
        raw = pd.read_csv(PHIUSIIL_RAW, usecols=["URL"], low_memory=False)["URL"].astype(str)
        urls.update(raw.tolist())
    for tier in TIER_ORDER:
        path = STREAM_DIR / f"{tier}_stream.csv"
        if path.exists():
            tier_urls = load_tier_stream(tier)["url"].astype(str)
            urls.update(tier_urls.tolist())
    return urls


def overlap_audit(frame: pd.DataFrame) -> dict[str, Any]:
    raw_sets = _load_url_sets()
    norm_sets = _load_normalized_sets(raw_sets)
    phiusiil_raw = _load_phiusiil_urls()
    phiusiil_norm = {normalize_url(u) for u in phiusiil_raw}

    urls = frame["url"].astype(str)
    normalized = urls.map(normalize_url)
    n = len(frame)

    def _count_overlap(candidates: pd.Series, ref: set[str]) -> int:
        return int(candidates.isin(ref).sum())

    raw_overlap = {name: _count_overlap(urls, s) for name, s in raw_sets.items()}
    norm_overlap = {name: _count_overlap(normalized, s) for name, s in norm_sets.items()}
    any_internal = raw_sets["train"] | raw_sets["validation"] | raw_sets["test"]
    any_internal_norm = norm_sets["train"] | norm_sets["validation"] | norm_sets["test"]

    return {
        "rows": n,
        "raw_overlap_train": raw_overlap["train"],
        "raw_overlap_validation": raw_overlap["validation"],
        "raw_overlap_test": raw_overlap["test"],
        "raw_overlap_any_internal": _count_overlap(urls, any_internal),
        "normalized_overlap_train": norm_overlap["train"],
        "normalized_overlap_validation": norm_overlap["validation"],
        "normalized_overlap_test": norm_overlap["test"],
        "normalized_overlap_any_internal": _count_overlap(normalized, any_internal_norm),
        "raw_overlap_phiusiil": _count_overlap(urls, phiusiil_raw),
        "normalized_overlap_phiusiil": _count_overlap(normalized, phiusiil_norm),
        "raw_overlap_fraction_any_internal": _count_overlap(urls, any_internal) / n if n else 0.0,
        "normalized_overlap_fraction_any_internal": _count_overlap(normalized, any_internal_norm) / n if n else 0.0,
    }


def clean_internal_overlap(frame: pd.DataFrame) -> pd.DataFrame:
    raw_sets = _load_url_sets()
    any_internal = raw_sets["train"] | raw_sets["validation"] | raw_sets["test"]
    mask = ~frame["url"].astype(str).isin(any_internal)
    cleaned = frame.loc[mask].sort_values("first_seen", kind="mergesort").reset_index(drop=True)
    return cleaned


def fe_v2_audit(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    urls = frame["url"].astype(str).tolist()
    parts: list[pd.DataFrame] = []
    failed: list[str] = []
    for start in range(0, len(urls), CHUNK_SIZE):
        chunk = urls[start : start + CHUNK_SIZE]
        try:
            feats = extract_features_batch(chunk, validate=False, canonicalize=True)
            parts.append(feats.loc[:, list(MODEL_FEATURE_COLUMNS)].astype(float))
        except Exception as exc:
            logger.error("FE v2 chunk failed at %d: %s", start, exc)
            failed.extend(chunk)
    if not parts:
        raise RuntimeError("FE v2 extraction produced no features.")
    features = pd.concat(parts, ignore_index=True)
    if len(features) != len(frame):
        raise RuntimeError("FE v2 row count mismatch.")

    # Train feature vectors
    train = pd.read_csv(TRAIN_CSV_PATH, usecols=["url", "label", *MODEL_FEATURE_COLUMNS])
    train_tuples = {
        tuple(row)
        for row in train.loc[:, list(MODEL_FEATURE_COLUMNS)].itertuples(index=False, name=None)
    }
    ext_tuples = list(features.itertuples(index=False, name=None))
    ext_unique = {t for t in ext_tuples}
    seen_in_train = sum(1 for t in ext_tuples if t in train_tuples)
    unique_count = len(ext_unique)
    redundancy = 1.0 - unique_count / len(ext_tuples) if ext_tuples else 0.0

    # Label conflicts on shared FE vectors between external and train
    train_vec_to_labels: dict[tuple, set[int]] = {}
    for vec, lab in zip(
        train.loc[:, list(MODEL_FEATURE_COLUMNS)].itertuples(index=False, name=None),
        train["label"].astype(int),
    ):
        train_vec_to_labels.setdefault(vec, set()).add(int(lab))

    ext_vec_to_labels: dict[tuple, set[int]] = {}
    for vec, lab in zip(ext_tuples, frame["label"].astype(int)):
        ext_vec_to_labels.setdefault(vec, set()).add(int(lab))

    cross_conflicts = 0
    for vec in ext_unique & train_vec_to_labels.keys():
        if ext_vec_to_labels.get(vec, set()) - train_vec_to_labels[vec]:
            cross_conflicts += 1

    stats = {
        "extraction_success_rate": (len(urls) - len(failed)) / len(urls) if urls else 0.0,
        "failed_url_count": len(failed),
        "failed_urls_sample": failed[:20],
        "unique_fe_v2_vectors": unique_count,
        "feature_vector_redundancy": redundancy,
        "rows_with_vectors_seen_in_train": seen_in_train,
        "fraction_vectors_seen_in_train": seen_in_train / len(ext_tuples) if ext_tuples else 0.0,
        "fraction_vectors_unseen_in_train": 1.0 - seen_in_train / len(ext_tuples) if ext_tuples else 0.0,
        "cross_dataset_fe_v2_label_conflicts": cross_conflicts,
    }
    out = frame.copy()
    out.loc[:, list(MODEL_FEATURE_COLUMNS)] = features.values
    return out, stats


def _plot_temporal(year_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    years = [r["year"] for r in year_rows]
    benign = [r.get("benign_count", 0) for r in year_rows]
    phishing = [r.get("phishing_count", 0) for r in year_rows]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(years, benign, label="benign", color="#4c72b0")
    ax.bar(years, phishing, bottom=benign, label="phishing", color="#c44e52")
    ax.set_xlabel("Year")
    ax.set_ylabel("Count")
    ax.set_title("DeepURLBench benign + phishing counts by year")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "temporal_distribution_by_year.png", dpi=160)
    plt.close(fig)


def _plot_prevalence(year_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    years = [r["year"] for r in year_rows]
    prev = [r["phishing_prevalence"] for r in year_rows]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(years, prev, marker="o")
    ax.set_xlabel("Year")
    ax.set_ylabel("Phishing prevalence")
    ax.set_title("DeepURLBench phishing prevalence by year (benign+phishing)")
    fig.tight_layout()
    fig.savefig(fig_dir / "phishing_prevalence_by_year.png", dpi=160)
    plt.close(fig)


def _write_audit_md(payload: dict[str, Any], path: Path) -> None:
    m = payload
    lines = [
        "# DeepURLBench External Validation — Dataset Audit",
        "",
        f"Generated (UTC): {m['acquisition_date']}",
        "",
        "## Acquisition",
        "",
        f"- **Source:** [{HF_REPO}]({HF_DATASET_URL})",
        f"- **File:** `{HF_FILE}` (full size {m['source_file_size_bytes']:,} bytes — **not** copied locally)",
        f"- **Method:** {m['acquisition_method']}",
        f"- **Bytes transferred (HTTP reads):** {m.get('bytes_transferred_total', 'n/a'):,}",
        "",
        "## Labels discovered (full corpus scan)",
        "",
        f"- **Unique labels:** {', '.join(m['corpus_scan']['unique_labels'])}",
        f"- **Counts:** {json.dumps(m['corpus_scan']['label_counts'])}",
        f"- **Kept for external study:** benign → 0, phishing → 1",
        f"- **Excluded:** malware (not mapped to phishing)",
        "",
        "## Temporal range (full corpus)",
        "",
        f"- **Min first_seen:** {m['corpus_scan']['min_first_seen']}",
        f"- **Max first_seen:** {m['corpus_scan']['max_first_seen']}",
        "",
        "## Selected chronological slice",
        "",
        f"- **Start:** {m['slice']['start']}",
        f"- **End:** {m['slice']['end']}",
        f"- **Rationale:** {m['slice']['rationale']}",
        f"- **Pre-clean rows:** {m['pre_clean']['rows']:,}",
        f"- **Benign:** {m['pre_clean']['benign_count']:,}",
        f"- **Phishing:** {m['pre_clean']['phishing_count']:,}",
        f"- **Prevalence:** {m['pre_clean']['phishing_prevalence']:.4f}",
        "",
        "## Cleaning (train/validation/test overlap removed)",
        "",
        f"- **Final rows:** {m['final']['rows']:,}",
        f"- **Benign:** {m['final']['benign_count']:,}",
        f"- **Phishing:** {m['final']['phishing_count']:,}",
        f"- **Prevalence:** {m['final']['phishing_prevalence']:.4f}",
        "",
        "## Duplicate audit (pre-clean slice)",
        "",
        json.dumps(m["duplicate_audit"], indent=2),
        "",
        "## Cross-dataset overlap (pre-clean slice)",
        "",
        json.dumps(m["overlap_audit"], indent=2),
        "",
        "## FE v2 audit (cleaned dataset)",
        "",
        json.dumps(m["fe_v2_audit"], indent=2),
        "",
        "## Suitability for frozen external DDAP validation",
        "",
        m["suitability_verdict"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_prepare(*, slice_spec: SliceSpec = DEFAULT_SLICE, stop_on_overlap: bool = True) -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = REPORT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta_file = get_hf_file_metadata(_hf_parquet_url())
    acquisition_date = datetime.now(timezone.utc).isoformat()

    logger.info("Pass 1: corpus temporal + label scan")
    corpus_scan = scan_corpus_statistics()

    logger.info("Pass 2: extract chronological slice")
    pre_clean, bytes_pass2 = extract_temporal_slice(slice_spec)
    if pre_clean.empty:
        raise RuntimeError("Temporal slice returned zero rows.")

    dup = duplicate_audit(pre_clean)
    overlap = overlap_audit(pre_clean)

    pre_stats = {
        "rows": len(pre_clean),
        "benign_count": int((pre_clean["label"] == 0).sum()),
        "phishing_count": int((pre_clean["label"] == 1).sum()),
        "phishing_prevalence": float(pre_clean["label"].mean()),
        "min_first_seen": pre_clean["first_seen"].min().isoformat(sep=" "),
        "max_first_seen": pre_clean["first_seen"].max().isoformat(sep=" "),
    }

    overlap_stop = overlap["raw_overlap_fraction_any_internal"] > OVERLAP_STOP_FRACTION
    cleaned = pre_clean
    fe_stats: dict[str, Any] = {}
    final_frame: pd.DataFrame | None = None

    if stop_on_overlap and overlap_stop:
        suitability = (
            f"**STOP:** {overlap['raw_overlap_fraction_any_internal']:.1%} of pre-clean rows overlap "
            f"train/validation/test (threshold {OVERLAP_STOP_FRACTION:.0%}). "
            "Final frozen dataset NOT written pending review."
        )
        logger.warning(suitability)
    else:
        logger.info("Cleaning internal overlap rows")
        cleaned = clean_internal_overlap(pre_clean)
        logger.info("FE v2 audit on %d cleaned URLs", len(cleaned))
        _, fe_stats = fe_v2_audit(cleaned)
        export_cols = ["url", "first_seen", "label"]
        cleaned[export_cols].to_parquet(OUTPUT_DIR / PARQUET_NAME, index=False)

    final_stats = {
        "rows": len(cleaned),
        "benign_count": int((cleaned["label"] == 0).sum()),
        "phishing_count": int((cleaned["label"] == 1).sum()),
        "phishing_prevalence": float(cleaned["label"].mean()) if len(cleaned) else None,
        "min_first_seen": cleaned["first_seen"].min().isoformat(sep=" ") if len(cleaned) else None,
        "max_first_seen": cleaned["first_seen"].max().isoformat(sep=" ") if len(cleaned) else None,
    }

    bytes_total = corpus_scan.get("bytes_transferred_pass1", 0) + bytes_pass2
    if not overlap_stop:
        suitability = (
            "Dataset is **conditionally suitable** for a small frozen external DDAP validation "
            "stream: chronological, both classes present, internal train/val/test overlap removed, "
            "FE v2 extraction successful. Gains are expected to be modest; this is an independent "
            "temporal holdout — not a relabelled extension of the training corpus."
        )
        if overlap["raw_overlap_phiusiil"] > 0:
            suitability += (
                f" Note: {overlap['raw_overlap_phiusiil']} rows also appear in PhiUSIIL "
                "(reported separately; not removed by policy)."
            )

    payload: dict[str, Any] = {
        "source_dataset": HF_REPO,
        "source_url": HF_DATASET_URL,
        "source_file": HF_FILE,
        "source_file_size_bytes": meta_file.size,
        "acquisition_method": (
            "Hugging Face parquet remote row-group reads via fsspec HTTP + pyarrow column pruning "
            "(columns: first_seen/label for scan; url/first_seen/label for slice). "
            "Full 1.09 GB file not stored in project."
        ),
        "acquisition_date": acquisition_date,
        "bytes_transferred_total": bytes_total,
        "corpus_scan": corpus_scan,
        "slice": {
            "start": slice_spec.start.isoformat(sep=" "),
            "end": slice_spec.end.isoformat(sep=" "),
            "rationale": slice_spec.rationale,
        },
        "pre_clean": pre_stats,
        "duplicate_audit": dup,
        "overlap_audit": overlap,
        "overlap_stop_triggered": overlap_stop,
        "final": final_stats,
        "fe_v2_audit": fe_stats,
        "suitability_verdict": suitability,
    }

    # Supporting artefacts
    pd.DataFrame(corpus_scan["year_distribution"]).to_csv(
        REPORT_DIR / "deepurlbench_year_distribution.csv", index=False
    )
    pd.DataFrame(corpus_scan["month_distribution_bp_only"]).to_csv(
        REPORT_DIR / "deepurlbench_month_distribution.csv", index=False
    )
    pd.DataFrame([overlap]).to_csv(REPORT_DIR / "deepurlbench_overlap_audit.csv", index=False)
    pd.DataFrame([dup]).to_csv(REPORT_DIR / "deepurlbench_duplicate_audit.csv", index=False)
    (REPORT_DIR / "deepurlbench_corpus_scan.json").write_text(
        json.dumps(corpus_scan, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "deepurlbench_audit_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    _plot_temporal(corpus_scan["year_distribution"], fig_dir)
    _plot_prevalence(corpus_scan["year_distribution"], fig_dir)

    _write_audit_md(payload, REPORT_DIR / "deepurlbench_dataset_audit.md")

    metadata = {
        "source_dataset": HF_REPO,
        "source_url": HF_DATASET_URL,
        "acquisition_method": payload["acquisition_method"],
        "acquisition_date": acquisition_date,
        "selected_temporal_range": payload["slice"],
        "pre_clean_row_count": pre_stats["rows"],
        "final_row_count": final_stats["rows"],
        "benign_count": final_stats["benign_count"],
        "phishing_count": final_stats["phishing_count"],
        "prevalence": final_stats["phishing_prevalence"],
        "duplicate_statistics": dup,
        "overlap_statistics": overlap,
        "fe_v2_statistics": fe_stats,
        "label_mapping": {"benign": 0, "phishing": 1},
        "excluded_labels": ["malware"],
        "overlap_stop_triggered": overlap_stop,
    }
    (OUTPUT_DIR / METADATA_NAME).write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DeepURLBench external validation dataset.")
    parser.add_argument(
        "--allow-high-overlap",
        action="store_true",
        help="Proceed with cleaning/saving even if overlap exceeds stop threshold.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    result = run_prepare(stop_on_overlap=not args.allow_high_overlap)
    print(json.dumps({"overlap_stop": result["overlap_stop_triggered"], "final_rows": result["final"]["rows"]}, indent=2))


if __name__ == "__main__":
    main()
