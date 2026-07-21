"""Read-only inspection of the PhiUSIIL Phishing URL Dataset.

Does not modify the dataset or any project source modules.
Run: python scripts/inspect_phiusiil_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "raw" / "urls" / "PhiUSIIL_Phishing_URL_Dataset.csv"
# Our pipeline contract (for schema comparison only — no FE execution).
PIPELINE_URL_COL = "url"
PIPELINE_LABEL_COL = "label"
PIPELINE_LABELS = {0, 1}


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def is_malformed_url(value: object) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    text = str(value).strip()
    if not text:
        return True
    # Accept scheme-less hostnames (as our FE does) and absolute URLs.
    try:
        parsed = urlparse(text if "://" in text else f"http://{text}")
        host = parsed.hostname
        if host is None or not str(host).strip():
            return True
        # Extremely short / clearly invalid hosts
        if "." not in host and host.lower() not in {"localhost"}:
            # still allow single-label hosts; only flag empty/odd control chars
            pass
        if any(ord(ch) < 32 for ch in text):
            return True
        return False
    except Exception:  # noqa: BLE001 - inspection only
        return True


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    section("0. Dataset location")
    print(f"Path: {DATA_PATH}")
    print(f"Exists: {DATA_PATH.exists()}")
    if not DATA_PATH.exists():
        print("ERROR: dataset file not found.")
        return 1
    print(f"File size on disk: {DATA_PATH.stat().st_size / (1024 ** 2):.2f} MB")

    print("\nLoading full CSV (inspection only)...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    section("1. Basic Information")
    print(f"Number of rows: {len(df):,}")
    print(f"Number of columns: {df.shape[1]}")
    print("\nColumn names:")
    for i, name in enumerate(df.columns.tolist(), start=1):
        print(f"  {i:2d}. {name}")
    print("\nData types:")
    print(df.dtypes.to_string())
    mem_bytes = df.memory_usage(deep=True).sum()
    print(f"\nDataset size in memory: {mem_bytes / (1024 ** 2):.2f} MB ({mem_bytes:,} bytes)")

    section("2. Preview — First 10 rows")
    print(df.head(10).to_string())
    section("2. Preview — Last 10 rows")
    print(df.tail(10).to_string())

    section("3. Missing Values")
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(4)
    miss_table = pd.DataFrame(
        {"missing_count": missing, "missing_pct": missing_pct}
    ).sort_values("missing_count", ascending=False)
    print(miss_table.to_string())
    print(f"\nColumns with any missing values: {(missing > 0).sum()}")
    print(f"Total missing cells: {int(missing.sum()):,}")

    section("4. Label Analysis")
    label_candidates = [c for c in df.columns if c.lower() in {"label", "class", "target", "result"}]
    label_col = "label" if "label" in df.columns else (label_candidates[0] if label_candidates else None)
    print(f"Identified label column: {label_col}")
    if label_col is None:
        print("ERROR: could not identify a label column.")
    else:
        labels = df[label_col]
        unique_vals = sorted(labels.dropna().unique().tolist(), key=lambda x: str(x))
        print(f"Unique label values ({len(unique_vals)}): {unique_vals}")
        counts = labels.value_counts(dropna=False)
        pct = (labels.value_counts(normalize=True, dropna=False) * 100).round(4)
        dist = pd.DataFrame({"count": counts, "pct": pct})
        print("\nClass distribution:")
        print(dist.to_string())
        encoded_01 = set(pd.Series(unique_vals).dropna().astype(object)) <= {0, 1, 0.0, 1.0}
        # stricter int check
        as_int_ok = False
        try:
            as_ints = set(pd.Series(unique_vals).astype(int).tolist())
            as_int_ok = as_ints <= {0, 1}
        except (TypeError, ValueError):
            as_int_ok = False
        print(f"\nLabels appear binary 0/1: {as_int_ok or encoded_01}")

    section("5. URL Analysis")
    url_candidates = [c for c in df.columns if c.lower() in {"url", "uri", "link", "website"}]
    url_col = "URL" if "URL" in df.columns else (url_candidates[0] if url_candidates else None)
    print(f"Identified URL column: {url_col}")
    if url_col is None:
        print("ERROR: could not identify a URL column.")
    else:
        urls = df[url_col]
        empty_mask = urls.isna() | (urls.astype(str).str.strip() == "") | (urls.astype(str).str.lower() == "nan")
        n_empty = int(empty_mask.sum())
        print(f"Non-empty URLs: {len(df) - n_empty:,}")
        print(f"Empty / null URLs: {n_empty:,}")
        n_dup_rows = int(urls.duplicated(keep=False).sum())
        n_dup_unique = int(urls.duplicated().sum())
        print(f"Duplicate URL rows (all copies of repeated URLs): {n_dup_rows:,}")
        print(f"Extra duplicate occurrences (beyond first): {n_dup_unique:,}")
        print(f"Unique URLs: {urls.nunique(dropna=True):,}")

        # Malformed check on full column (vectorized-ish via apply — dataset ~235k ok)
        print("Scanning for malformed URLs...")
        malformed_mask = urls.map(is_malformed_url)
        n_malformed = int(malformed_mask.sum())
        print(f"Invalid / malformed URLs (heuristic): {n_malformed:,}")
        if n_malformed > 0:
            print("Examples of malformed URLs:")
            print(urls[malformed_mask].head(10).to_string())

    section("6. Schema Comparison vs Deployed URL Pipeline")
    print("Our pipeline identity contract:")
    print(f"  URL column expected:   '{PIPELINE_URL_COL}' (string)")
    print(f"  Label column expected: '{PIPELINE_LABEL_COL}' (int 0/1)")
    print("  Model consumes Catalog v2 engineered features extracted FROM url,")
    print("  not vendor precomputed feature columns.")
    print()
    print(f"PhiUSIIL URL column:   {url_col}")
    print(f"PhiUSIIL label column: {label_col}")
    if label_col is not None:
        uniq = sorted(df[label_col].dropna().unique().tolist(), key=lambda x: str(x))
        try:
            mapped = set(int(v) for v in uniq)
            print(f"Labels already encoded as 0/1: {mapped <= {0, 1}} (values={mapped})")
            if mapped <= {0, 1}:
                print("Required mapping: none (already 0/1). Confirm semantic: 1=phishing, 0=legitimate.")
            else:
                print(f"Required mapping: map {mapped} -> {{0,1}} with documented class semantics.")
        except (TypeError, ValueError):
            print(f"Labels NOT numeric 0/1. Unique={uniq}")
            print("Required mapping: encode string/categorical labels to 0/1 with explicit semantics.")
    ignore_cols = [c for c in df.columns if c not in {url_col, label_col}]
    print(f"\nAdditional columns to ignore for our FE path: {len(ignore_cols)}")
    print("(PhiUSIIL ships many pre-extracted lexical/HTML features; our pipeline re-extracts Catalog v2 features.)")
    print("\nCan this dataset be directly passed into existing FE pipeline?")
    print("  NO — not as-is.")
    print("  Required adapter steps before FE/inference:")
    print("    1) Select URL + label columns only.")
    print(f"    2) Rename '{url_col}' -> '{PIPELINE_URL_COL}', '{label_col}' -> '{PIPELINE_LABEL_COL}'.")
    print("    3) Ensure label dtype int {{0,1}} with phishing=1.")
    print("    4) Drop/ignore all other PhiUSIIL feature columns.")
    print("    5) Run Catalog v2 feature extractors on the renamed url column.")
    print("    6) Only then score with the LightGBM ModelBundle / adaptive pipeline.")

    section("7. Concise Compatibility Summary")
    print("Compatible with current URL phishing model?")
    print("  PARTIALLY — URLs + binary labels are usable AFTER a thin schema adapter.")
    print("  The 50+ PhiUSIIL engineered columns are NOT the Catalog v2 contract.")
    print()
    print("Changes required before inference:")
    print("  - Column rename URL->url, keep label")
    print("  - Verify label semantics (0 legitimate / 1 phishing)")
    print("  - Ignore vendor features; run our FE on url strings")
    print("  - Optional: deduplicate URLs; filter empty/malformed rows")
    print()
    print("Data quality issues to address:")
    if url_col is not None:
        empty_mask = df[url_col].isna() | (df[url_col].astype(str).str.strip() == "")
        print(f"  - Empty URLs: {int(empty_mask.sum()):,}")
        print(f"  - Duplicate URL occurrences (beyond first): {int(df[url_col].duplicated().sum()):,}")
        print(f"  - Malformed URLs (heuristic): {int(df[url_col].map(is_malformed_url).sum()):,}")
    miss_any = int((df.isna().sum() > 0).sum())
    print(f"  - Columns with missing values: {miss_any}")
    print("  - Domain shift risk: PhiUSIIL is external to Tranco/PhishTank master; treat as OOD/adaptive eval set, not train mix-in without protocol.")
    print("\nInspection complete. No dataset or project files were modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
