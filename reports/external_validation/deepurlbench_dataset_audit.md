# DeepURLBench External Validation — Dataset Audit

Generated (UTC): 2026-07-24T11:39:14.891656+00:00

## Acquisition

- **Source:** [DeepInstinct/DeepURLBench](https://huggingface.co/datasets/DeepInstinct/DeepURLBench)
- **File:** `urls_without_dns.parquet` (full size 1,094,091,115 bytes — **not** copied locally)
- **Method:** Hugging Face parquet remote row-group reads via fsspec HTTP + pyarrow column pruning (columns: first_seen/label for scan; url/first_seen/label for slice). Full 1.09 GB file not stored in project.
- **Bytes transferred (HTTP reads):** 1,279,604,779

## Labels discovered (full corpus scan)

- **Unique labels:** benign, malware, phishing
- **Counts:** {"benign": 12673935, "phishing": 6761477, "malware": 2757512}
- **Kept for external study:** benign → 0, phishing → 1
- **Excluded:** malware (not mapped to phishing)

## Temporal range (full corpus)

- **Min first_seen:** 2010-06-01 12:19:31
- **Max first_seen:** 2023-03-08 07:52:01

## Selected chronological slice

- **Start:** 2022-12-01 00:00:00
- **End:** 2022-12-02 23:59:59
- **Rationale:** After full-corpus temporal audit, 2022-12-01 through 2022-12-02 yields ~50,000 benign+phishing rows in chronological order with both classes represented (late-2022, pre-2023 partial year). Selected by timestamp only — not model difficulty or performance.
- **Pre-clean rows:** 50,399
- **Benign:** 41,964
- **Phishing:** 8,435
- **Prevalence:** 0.1674

## Cleaning (train/validation/test overlap removed)

- **Final rows:** 50,399
- **Benign:** 41,964
- **Phishing:** 8,435
- **Prevalence:** 0.1674

## Duplicate audit (pre-clean slice)

{
  "rows": 50399,
  "unique_raw_urls": 50399,
  "exact_duplicate_url_rows": 0,
  "exact_duplicate_url_label_rows": 0,
  "urls_with_conflicting_labels": 0,
  "rows_with_conflicting_labels": 0,
  "unique_normalized_urls": 48318,
  "duplicate_normalized_url_rows": 4068,
  "normalized_urls_with_conflicting_labels": 0,
  "rows_with_normalized_label_conflicts": 0
}

## Cross-dataset overlap (pre-clean slice)

{
  "rows": 50399,
  "raw_overlap_train": 0,
  "raw_overlap_validation": 0,
  "raw_overlap_test": 0,
  "raw_overlap_any_internal": 0,
  "normalized_overlap_train": 134,
  "normalized_overlap_validation": 12,
  "normalized_overlap_test": 12,
  "normalized_overlap_any_internal": 158,
  "raw_overlap_phiusiil": 69,
  "normalized_overlap_phiusiil": 338,
  "raw_overlap_fraction_any_internal": 0.0,
  "normalized_overlap_fraction_any_internal": 0.003134982836961051
}

## FE v2 audit (cleaned dataset)

{
  "extraction_success_rate": 1.0,
  "failed_url_count": 0,
  "failed_urls_sample": [],
  "unique_fe_v2_vectors": 24391,
  "feature_vector_redundancy": 0.5160419849600191,
  "rows_with_vectors_seen_in_train": 14215,
  "fraction_vectors_seen_in_train": 0.28204924700886924,
  "fraction_vectors_unseen_in_train": 0.7179507529911308,
  "cross_dataset_fe_v2_label_conflicts": 851
}

## Suitability for frozen external DDAP validation

Dataset is **conditionally suitable** for a small frozen external DDAP validation stream: chronological, both classes present, internal train/val/test overlap removed, FE v2 extraction successful. Gains are expected to be modest; this is an independent temporal holdout — not a relabelled extension of the training corpus. Note: 69 rows also appear in PhiUSIIL (reported separately; not removed by policy).
