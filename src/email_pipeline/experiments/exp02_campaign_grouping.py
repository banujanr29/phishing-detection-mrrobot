"""EXP_EMAIL_02 — Campaign / template grouping validation experiment.

Produces experiment evidence only. Does not modify production manifests or Notebook 02.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from email_pipeline.preprocessing import (
    NEAR_DUP_CANDIDATE_MIN_JACCARD,
    NEAR_DUP_CANDIDATE_VERSION,
    RANDOM_SEED,
    build_near_dup_shingle_map,
    candidate_pairs_from_index,
    conservative_normalize,
    pairs_to_dataframe,
    preview_text,
    safe_text,
    sha256_file,
    word_shingles,
)

EXPERIMENT_ID = "EXP_EMAIL_02"
EXPERIMENT_NAME = "CAMPAIGN_GROUPING_VALIDATION"
EXPERIMENT_VERSION = "1.0.0"
REPORT_DIR_REL = "reports/email_preprocessing/experiments/exp02_campaign_grouping"

WORKING_MANIFEST_REL = "datasets/processed/emails/email_record_manifest_v1_working.csv"
EXPECTED_WORKING_MANIFEST_SHA256 = (
    "dbe88fbca66c21dcfdde7c7b2140223278d9fe5da15ca43a6571b51eedc2403a"
)
EXPECTED_WORKING_MANIFEST_ROWS = 87786

PAIR_REVIEW_SEED = 42
PAIR_REVIEW_TARGET = 200
EXPLORATORY_THRESHOLDS = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

SIMILARITY_BANDS = [
    ("very_high", 0.90, 1.01),
    ("high", 0.80, 0.90),
    ("moderate_high", 0.70, 0.80),
    ("borderline", 0.60, 0.70),
    ("lower_control", NEAR_DUP_CANDIDATE_MIN_JACCARD, 0.60),
]

SOURCE_PAIR_STRATA = [
    ("nazario_nazario", "nazario", "nazario"),
    ("phishfuzzer_phishfuzzer", "phishfuzzer_original_seed_v1", "phishfuzzer_original_seed_v1"),
    ("nazario_phishfuzzer", "nazario", "phishfuzzer_original_seed_v1"),
]


def verify_working_manifest(project_root: Path) -> dict[str, Any]:
    path = project_root / WORKING_MANIFEST_REL
    if not path.exists():
        raise FileNotFoundError(f"Working manifest not found: {path}")
    file_sha256 = sha256_file(path)
    if file_sha256 != EXPECTED_WORKING_MANIFEST_SHA256:
        raise ValueError(
            f"Working manifest SHA-256 mismatch: expected {EXPECTED_WORKING_MANIFEST_SHA256}, "
            f"got {file_sha256}"
        )
    manifest = pd.read_csv(path, low_memory=False)
    row_count = int(len(manifest))
    unique_ids = int(manifest["email_id"].nunique())
    if row_count != EXPECTED_WORKING_MANIFEST_ROWS or unique_ids != EXPECTED_WORKING_MANIFEST_ROWS:
        raise ValueError(
            f"Working manifest row/ID mismatch: rows={row_count}, unique={unique_ids}, "
            f"expected={EXPECTED_WORKING_MANIFEST_ROWS}"
        )
    return {
        "path": WORKING_MANIFEST_REL,
        "sha256": file_sha256,
        "row_count": row_count,
        "unique_email_id": unique_ids,
        "unique_source_record_id": int(manifest["source_record_id"].nunique()),
    }


def select_provisional_positive_population(manifest: pd.DataFrame) -> pd.DataFrame:
    real = (
        (manifest["source_dataset"] == "nazario")
        & (manifest["semantic_class"] == "phishing")
        & (manifest["language"] == "en")
        & (manifest["eligibility_status"] == "ELIGIBLE")
        & manifest["is_canonical"]
    )
    supplementary = (
        (manifest["source_dataset"] == "phishfuzzer_original_seed_v1")
        & (manifest["audit_category"] == "CLEAR_PHISHING")
        & (manifest["language"] == "en")
        & (manifest["eligibility_status"] == "ELIGIBLE")
        & manifest["is_canonical"]
    )
    positives = manifest.loc[real | supplementary].copy()
    return positives


def generate_positive_candidate_pairs(positives: pd.DataFrame) -> pd.DataFrame:
    shingle_map, source_map = build_near_dup_shingle_map(positives)
    within_pairs: list[tuple[int, int, float]] = []
    for _, subset in positives.groupby("source_dataset"):
        within_pairs.extend(
            candidate_pairs_from_index(
                subset.index.tolist(),
                shingle_map,
                require_cross_source=False,
            )
        )
    cross_pairs = candidate_pairs_from_index(
        positives.index.tolist(),
        shingle_map,
        require_cross_source=True,
        source_map=source_map,
    )

    within_df = pairs_to_dataframe(
        positives,
        within_pairs,
        scope="positive_within_source",
        review_status="TEXT_NEAR_DUPLICATE_CANDIDATE",
    )
    cross_df = pairs_to_dataframe(
        positives,
        cross_pairs,
        scope="positive_cross_source",
        review_status="TEXT_NEAR_DUPLICATE_CANDIDATE",
    )
    if within_df.empty and cross_df.empty:
        return pd.DataFrame()
    if within_df.empty:
        return cross_df
    if cross_df.empty:
        return within_df
    combined = pd.concat([within_df, cross_df], ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["email_id_a", "email_id_b"], keep="first"
    )
    return combined.sort_values("jaccard_similarity", ascending=False).reset_index(drop=True)


def similarity_distribution_report(pairs: pd.DataFrame) -> dict[str, Any]:
    if pairs.empty:
        return {
            "candidate_pair_count": 0,
            "min": None,
            "median": None,
            "quartiles": {},
            "high_percentiles": {},
            "max": None,
            "counts_at_or_above_threshold": {},
        }
    sims = pairs["jaccard_similarity"].astype(float)
    quartiles = sims.quantile([0.25, 0.5, 0.75]).to_dict()
    high_pct = sims.quantile([0.90, 0.95, 0.99]).to_dict()
    counts = {str(t): int((sims >= t).sum()) for t in EXPLORATORY_THRESHOLDS}
    return {
        "candidate_pair_count": int(len(pairs)),
        "min": float(sims.min()),
        "median": float(sims.median()),
        "quartiles": {str(k): float(v) for k, v in quartiles.items()},
        "high_percentiles": {str(k): float(v) for k, v in high_pct.items()},
        "max": float(sims.max()),
        "counts_at_or_above_threshold": counts,
    }


def similarity_band(sim: float) -> str:
    for name, low, high in SIMILARITY_BANDS:
        if low <= sim < high or (name == "very_high" and sim >= low):
            return name
    return "below_min"


def source_pair_label(source_a: str, source_b: str) -> str:
    ordered = tuple(sorted((source_a, source_b)))
    if ordered == ("nazario", "nazario"):
        return "nazario_nazario"
    if ordered == ("phishfuzzer_original_seed_v1", "phishfuzzer_original_seed_v1"):
        return "phishfuzzer_phishfuzzer"
    return "nazario_phishfuzzer"


def shared_features_summary(row: pd.Series) -> str:
    subj_a = conservative_normalize(row["subject_preview_a"])
    subj_b = conservative_normalize(row["subject_preview_b"])
    body_a = conservative_normalize(row["body_preview_a"])
    body_b = conservative_normalize(row["body_preview_b"])
    sim = float(row["jaccard_similarity"])
    notes: list[str] = []
    if subj_a and subj_b and subj_a == subj_b:
        notes.append("identical normalized subject preview")
    elif subj_a and subj_b and (subj_a in subj_b or subj_b in subj_a):
        notes.append("subject preview substring overlap")
    if body_a and body_b and body_a == body_b:
        notes.append("identical normalized body preview")
    shingles_a = word_shingles(safe_text(row["subject_preview_a"]) + "\n" + safe_text(row["body_preview_a"]))
    shingles_b = word_shingles(safe_text(row["subject_preview_b"]) + "\n" + safe_text(row["body_preview_b"]))
    notes.append(f"jaccard={sim:.3f}")
    notes.append(f"shared_shingles={len(shingles_a & shingles_b)}")
    notes.append(f"union_shingles={len(shingles_a | shingles_b)}")
    return "; ".join(notes)


def stratified_pair_review_sample(pairs: pd.DataFrame, *, seed: int = PAIR_REVIEW_SEED) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    pairs = pairs.copy()
    pairs["similarity_band"] = pairs["jaccard_similarity"].astype(float).map(similarity_band)
    pairs["source_pair_stratum"] = pairs.apply(
        lambda r: source_pair_label(str(r["source_dataset_a"]), str(r["source_dataset_b"])),
        axis=1,
    )

    strata = pairs.groupby(["similarity_band", "source_pair_stratum"], dropna=False)
    n_strata = max(1, strata.ngroups)
    per_stratum = max(1, PAIR_REVIEW_TARGET // n_strata)

    sampled_parts: list[pd.DataFrame] = []
    for _, group in strata:
        take = min(per_stratum, len(group))
        if take <= 0:
            continue
        idx = rng.choice(group.index.to_numpy(), size=take, replace=False)
        sampled_parts.append(group.loc[idx])

    if not sampled_parts:
        return pd.DataFrame()

    sample = pd.concat(sampled_parts, ignore_index=True).drop_duplicates(
        subset=["email_id_a", "email_id_b"]
    )
    if len(sample) > PAIR_REVIEW_TARGET:
        sample = sample.sample(n=PAIR_REVIEW_TARGET, random_state=seed).reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for _, row in sample.iterrows():
        rows.append(
            {
                "pair_id": row["pair_id"],
                "record_a_id": row["email_id_a"],
                "record_b_id": row["email_id_b"],
                "source_a": row["source_dataset_a"],
                "source_b": row["source_dataset_b"],
                "similarity_score": row["jaccard_similarity"],
                "subject_a": row["subject_preview_a"],
                "subject_b": row["subject_preview_b"],
                "body_preview_a": row["body_preview_a"],
                "body_preview_b": row["body_preview_b"],
                "shared_features_summary": shared_features_summary(row),
                "similarity_band": row["similarity_band"],
                "source_pair_stratum": row["source_pair_stratum"],
                "review_label": "",
                "review_basis": "",
            }
        )
    return pd.DataFrame(rows)


def inspect_prior_review_labels(project_root: Path) -> dict[str, Any]:
    prior_path = project_root / "datasets/processed/emails/email_near_duplicate_review_sample_v1.csv"
    if not prior_path.exists():
        return {"path": str(prior_path), "exists": False, "genuine_labels_found": False, "label_count": 0}
    prior = pd.read_csv(prior_path)
    label_col = "human_review_label" if "human_review_label" in prior.columns else None
    if label_col is None:
        return {
            "path": str(prior_path.relative_to(project_root)).replace("\\", "/"),
            "exists": True,
            "genuine_labels_found": False,
            "label_count": 0,
            "note": "No human_review_label column present.",
        }
    filled = prior[label_col].fillna("").astype(str).str.strip()
    genuine = prior[filled.ne("")]
    phishing_related = genuine[
        genuine["semantic_class_a"].eq("phishing") & genuine["semantic_class_b"].eq("phishing")
    ]
    allowed = {"SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE", "NOT_RELATED", "AMBIGUOUS"}
    labelled = phishing_related[filled.loc[phishing_related.index].isin(allowed)]
    return {
        "path": str(prior_path.relative_to(project_root)).replace("\\", "/"),
        "exists": True,
        "genuine_labels_found": len(labelled) > 0,
        "label_count": int(len(labelled)),
        "total_prior_sample_rows": int(len(prior)),
        "note": (
            "Notebook 02 near-duplicate review sample contains candidate pairs only; "
            "human_review_label values are empty."
            if len(labelled) == 0
            else "Some prior phishing pair labels exist."
        ),
    }


def write_system_artifact_review(project_root: Path, manifest: pd.DataFrame) -> dict[str, Any]:
    review_rows = manifest[manifest["eligibility_status"] == "REVIEW_REQUIRED"]
    if review_rows.empty:
        content = "# System Artifact Review\n\nNo REVIEW_REQUIRED records found.\n"
        (project_root / REPORT_DIR_REL / "system_artifact_review.md").write_text(content, encoding="utf-8")
        return {}

    row = review_rows.iloc[0]
    recommendation = "EXCLUDE_SYSTEM_ARTIFACT"
    basis = (
        "Subject and body match the canonical mbox folder-internal placeholder text flagged in "
        "Notebook 01/02 artifact rules. The content is not phishing email prose."
    )
    content = f"""# System Artifact Review

**Experiment:** EXP_EMAIL_02  
**Purpose:** Document the single remaining Notebook 02 `REVIEW_REQUIRED` record for later preprocessing finalization.

## Flagged record

| Field | Value |
|-------|-------|
| source_record_id | `{row['source_record_id']}` |
| source_dataset | `{row['source_dataset']}` |
| eligibility_status | `{row['eligibility_status']}` |
| primary_disposition_reason | `{row['primary_disposition_reason']}` |

## Content characteristics

**Subject preview:** {preview_text(row['subject_original'], 120)}

**Body preview:** {preview_text(row['body_original'], 240)}

## Existing preprocessing status

Notebook 02 applies rule `nazario_artifact_v1_dont_delete_folder` with `auto_exclusion_approved=False`, leaving the record in `REVIEW_REQUIRED` / `SYSTEM_ARTIFACT_REVIEW`.

## Recommended disposition (evidence only)

| Recommendation | `{recommendation}` |
|----------------|----------------------|

**Basis:** {basis}

This recommendation is experiment evidence only. Notebook 02 eligibility was not modified.
"""
    out_path = project_root / REPORT_DIR_REL / "system_artifact_review.md"
    out_path.write_text(content, encoding="utf-8")
    return {
        "source_record_id": row["source_record_id"],
        "recommendation": recommendation,
        "basis": basis,
    }


def write_methodology(project_root: Path, summary: dict[str, Any]) -> None:
    method = summary["near_duplicate_method"]
    content = f"""# EXP_EMAIL_02 — Campaign Grouping Validation Methodology

## Research question

What similarity rule provides a defensible grouping of related phishing emails into
template/leakage groups without incorrectly merging independent phishing campaigns?

## Conceptual distinction

| Term | Meaning in this experiment |
|------|----------------------------|
| TEXT_NEAR_DUPLICATE | Candidate pair linked by shingle Jaccard similarity |
| TEMPLATE_GROUP | Connected component under a validated similarity threshold (not claimed as real-world campaign attribution) |
| CAMPAIGN_RELATED | Reserved for evidence-supported attacker-campaign identity (not inferred here) |

Near-duplicate similarity does **not** automatically imply a real-world campaign. If validated,
the preferred downstream terminology is **LEAKAGE_GROUP** (partition-safe template grouping).

## Input verification

| Check | Result |
|-------|--------|
| Working manifest SHA-256 | `{summary['working_manifest_verification']['sha256']}` |
| Rows | {summary['working_manifest_verification']['row_count']} |
| Unique email_id | {summary['working_manifest_verification']['unique_email_id']} |

## Positive study population

Provisional positive universe = REAL_PHISHING_POOL + SUPPLEMENTARY_PHISHING_POOL (canonical, language-eligible).

| Source | Count |
|--------|------:|
| Nazario | {summary['positive_population']['nazario']} |
| PhishFuzzer CLEAR | {summary['positive_population']['phishfuzzer_clear']} |
| **Total** | **{summary['positive_population']['total']}** |

Exact/normalized duplicates were handled by existing Notebook 02 canonicalization and are not redesigned here.

## Existing near-duplicate method (Notebook 02)

| Component | Implementation |
|-----------|----------------|
| Text representation | `conservative_normalize(subject) + "\\n" + conservative_normalize(body)` |
| Tokenization | Word-level 5-grams (`word_shingles`, k=5); short texts collapse to single `__token__` shingle |
| Similarity | Jaccard index over shingle sets (symmetric) |
| Blocking | Rare-shingle inverted index (`1 < df <= 8`), max 48 blocking shingles per record |
| Candidate gate | ≥3 shared blocking shingles, then Jaccard ≥ `{method['exploratory_min_jaccard']}` |
| Candidate generation version | `{method['candidate_generation_version']}` |
| Empty/short handling | Empty text → empty shingle set; very short text → single token shingle |
| Scope in EXP02 | Provisional positives only; negatives excluded from campaign study |

## Threshold evaluation rule (for future labelled review)

| review_label | Intended use |
|--------------|--------------|
| SAME_TEMPLATE_STRONG | Grouping positive |
| RELATED_TEMPLATE | Analyse separately |
| NOT_RELATED | Grouping negative |
| AMBIGUOUS | Exclude from threshold scoring |

## False merge vs false split

- **False merge:** unrelated emails grouped together (reduces apparent diversity).
- **False split:** related templates left separate (allows partition leakage).

Threshold selection must balance both; optimizing only for merge reduction risks partition leakage.

## Transitive chaining

Connected components under pairwise edges can chain A–B–C even when A and C are weakly related.
EXP02 documents this risk; complete-linkage or stricter constraints require validated evidence before adoption.

## Future use

- **EXP03 positive-data sufficiency:** nested positive fractions must select whole leakage/template groups.
- **Future splits:** one leakage/template group must belong to only one partition.

## Experiment status

**{summary['exp02_status']}**

{summary.get('status_note', '')}
"""
    (project_root / REPORT_DIR_REL / "methodology.md").write_text(content, encoding="utf-8")


def run_experiment(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    manifest_verification = verify_working_manifest(project_root)
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    positives = select_provisional_positive_population(manifest)

    source_counts = positives["source_dataset"].value_counts().astype(int).to_dict()
    positive_population = {
        "total": int(len(positives)),
        "nazario": int(source_counts.get("nazario", 0)),
        "phishfuzzer_clear": int(source_counts.get("phishfuzzer_original_seed_v1", 0)),
    }

    pairs = generate_positive_candidate_pairs(positives)
    sim_dist = similarity_distribution_report(pairs)

    band_rows: list[dict[str, Any]] = []
    if not pairs.empty:
        pairs = pairs.copy()
        pairs["similarity_band"] = pairs["jaccard_similarity"].astype(float).map(similarity_band)
        for band, group in pairs.groupby("similarity_band"):
            band_rows.append({"similarity_band": band, "pair_count": int(len(group))})

    pair_review = stratified_pair_review_sample(pairs)
    pair_review.to_csv(report_dir / "pair_review_sample.csv", index=False, na_rep="")

    prior_labels = inspect_prior_review_labels(project_root)
    artifact_review = write_system_artifact_review(project_root, manifest)

    def count_filled_labels(series: pd.Series) -> int:
        if series.empty:
            return 0
        text = series.fillna("").astype(str).str.strip()
        return int(text.ne("").sum())

    labelled_count = count_filled_labels(pair_review.get("review_label", pd.Series(dtype=str)))
    genuine_prior = bool(prior_labels.get("genuine_labels_found", False))
    sufficient_labels = labelled_count > 0 or genuine_prior

    if sufficient_labels:
        exp02_status = "THRESHOLD_VALIDATED"
        status_note = "Labelled pair evidence was available for threshold evaluation."
    else:
        exp02_status = "PAIR_REVIEW_REQUIRED"
        status_note = (
            "Candidate generation and stratified pair sampling succeeded. "
            "Genuine pair-review labels are required before selecting a campaign/template threshold."
        )

    sim_dist_df = pd.DataFrame(
        [
            {"metric": "candidate_pair_count", "value": sim_dist["candidate_pair_count"]},
            {"metric": "min", "value": sim_dist["min"]},
            {"metric": "median", "value": sim_dist["median"]},
            {"metric": "q25", "value": sim_dist["quartiles"].get("0.25")},
            {"metric": "q75", "value": sim_dist["quartiles"].get("0.75")},
            {"metric": "p90", "value": sim_dist["high_percentiles"].get("0.9")},
            {"metric": "p95", "value": sim_dist["high_percentiles"].get("0.95")},
            {"metric": "p99", "value": sim_dist["high_percentiles"].get("0.99")},
            {"metric": "max", "value": sim_dist["max"]},
        ]
        + [
            {"metric": f"pairs_gte_{threshold}", "value": sim_dist["counts_at_or_above_threshold"].get(str(threshold), 0)}
            for threshold in EXPLORATORY_THRESHOLDS
        ]
    )
    sim_dist_df.to_csv(report_dir / "similarity_distribution.csv", index=False)

    if not band_rows:
        pd.DataFrame(columns=["similarity_band", "pair_count"]).to_csv(
            report_dir / "similarity_band_counts.csv", index=False
        )
    else:
        pd.DataFrame(band_rows).to_csv(report_dir / "similarity_band_counts.csv", index=False)

    execution_ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    summary: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_version": EXPERIMENT_VERSION,
        "execution_timestamp_utc": execution_ts,
        "python_version": sys.version,
        "platform": platform.platform(),
        "working_manifest_verification": manifest_verification,
        "positive_population": positive_population,
        "near_duplicate_method": {
            "text_representation": "conservative_normalize(subject) + newline + conservative_normalize(body)",
            "normalization": "NFKC casefold, whitespace collapse (conservative_normalize)",
            "tokenization": "word-level 5-gram shingles; short text -> single __token__ shingle",
            "similarity_measure": "Jaccard index over shingle sets (symmetric)",
            "blocking_strategy": "rare-shingle inverted index (1 < document frequency <= 8)",
            "min_shared_blocking_shingles": 3,
            "exploratory_min_jaccard": NEAR_DUP_CANDIDATE_MIN_JACCARD,
            "candidate_generation_version": NEAR_DUP_CANDIDATE_VERSION,
            "subject_body_combined": True,
            "empty_short_handling": "empty -> no shingles; very short -> single token shingle",
        },
        "similarity_distribution": sim_dist,
        "similarity_band_counts": band_rows,
        "pair_review_sample": {
            "path": f"{REPORT_DIR_REL}/pair_review_sample.csv",
            "rows": int(len(pair_review)),
            "sampling_seed": PAIR_REVIEW_SEED,
            "target_size": PAIR_REVIEW_TARGET,
            "similarity_band_distribution": (
                pair_review["similarity_band"].value_counts().astype(int).to_dict()
                if not pair_review.empty
                else {}
            ),
            "source_pair_distribution": (
                pair_review["source_pair_stratum"].value_counts().astype(int).to_dict()
                if not pair_review.empty
                else {}
            ),
        },
        "prior_review_labels": prior_labels,
        "genuine_reviewed_labels_found": genuine_prior,
        "genuine_reviewed_label_count": int(prior_labels.get("label_count", 0)),
        "system_artifact_review": artifact_review,
        "proposed_grouping_terminology": "LEAKAGE_GROUP",
        "terminology_rationale": (
            "Validated textual similarity supports partition-safe template grouping without claiming "
            "real-world attacker campaign attribution."
        ),
        "exp02_status": exp02_status,
        "status_note": status_note,
        "threshold_selected": None,
        "remaining_work_before_corpus_v1": [
            "Complete stratified pair review (pair_review_sample.csv)",
            "Evaluate candidate thresholds against labelled pairs",
            "Analyse transitive chaining under selected threshold",
            "Select final near-duplicate campaign/template threshold",
            "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
            "Freeze Email Corpus v1",
            "Define leakage-safe train/validation/test partitions",
        ],
    }

    write_methodology(project_root, summary)
    (report_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_experiment(root)
    print(json.dumps({"exp02_status": result["exp02_status"], "pair_review_rows": result["pair_review_sample"]["rows"]}, indent=2))
