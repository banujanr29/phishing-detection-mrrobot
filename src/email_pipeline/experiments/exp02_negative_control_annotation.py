"""EXP_EMAIL_02 — negative-control probe pair annotation stage."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import (
    EXPERIMENT_ID,
    REPORT_DIR_REL,
    WORKING_MANIFEST_REL,
    sha256_file,
)

PAIR_SAMPLE_REL = f"{REPORT_DIR_REL}/pair_review_sample.csv"
from email_pipeline.experiments.exp02_pair_annotation import (
    ALLOWED_LABELS,
    annotate_pair,
    core_text,
    load_manifest_lookup,
)
from email_pipeline.preprocessing import conservative_normalize, safe_text

ANNOTATION_VERSION = "exp02_negative_control_annotation_v1"
NEGATIVE_SAMPLE_REL = f"{REPORT_DIR_REL}/negative_control_pair_sample.csv"
ANNOTATED_REL = f"{REPORT_DIR_REL}/negative_control_pair_annotated_v1.csv"
SUMMARY_REL = f"{REPORT_DIR_REL}/negative_control_review_summary.json"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"

EXPECTED_SAMPLE_SHA256 = (
    "b1f2ac9237e9e2413a3f010074b58ced413b2afdaec1fdedc389f27ac7a20b58"
)
DOCUMENTED_PRIOR_SHA256 = (
    "a700e1252e826ac0e4d88c343fb0b7c50fa869a521337195b044ad13b5e9c8d6"
)
EXPECTED_SAMPLE_ROWS = 102
NEGATIVE_CONTROL_SEED = 43

BRAND_TOKENS = {
    "netflix", "usaa", "zimbra", "cpanel", "microsoft", "paypal", "amazon", "apple",
    "dropbox", "docusign", "office365", "office 365", "bank", "absa", "nedbank",
}


def canonical_pair_key(record_a: str, record_b: str) -> tuple[str, str]:
    return tuple(sorted((str(record_a), str(record_b))))


def detect_brands(subject: object, body: object) -> set[str]:
    text = conservative_normalize(safe_text(subject) + "\n" + safe_text(body))
    return {token for token in BRAND_TOKENS if token in text}


def verify_frozen_negative_control_sample(project_root: Path) -> dict[str, Any]:
    path = project_root / NEGATIVE_SAMPLE_REL
    df = pd.read_csv(path)
    file_sha256 = sha256_file(path)

    if len(df) != EXPECTED_SAMPLE_ROWS or df["pair_id"].nunique() != EXPECTED_SAMPLE_ROWS:
        raise ValueError(
            f"NEGATIVE_CONTROL_INPUT_MISMATCH: expected {EXPECTED_SAMPLE_ROWS} rows, got {len(df)}"
        )
    if file_sha256 != EXPECTED_SAMPLE_SHA256:
        raise ValueError(
            f"NEGATIVE_CONTROL_INPUT_MISMATCH: SHA-256 mismatch expected {EXPECTED_SAMPLE_SHA256}, got {file_sha256}"
        )

    empty_labels = df["review_label"].fillna("").astype(str).str.strip().eq("").all()
    empty_basis = df["review_basis"].fillna("").astype(str).str.strip().eq("").all()
    if not empty_labels or not empty_basis:
        raise ValueError("NEGATIVE_CONTROL_INPUT_MISMATCH: review fields must be empty in frozen sample.")

    original = pd.read_csv(project_root / PAIR_SAMPLE_REL)
    original_keys = {
        canonical_pair_key(r["record_a_id"], r["record_b_id"]) for _, r in original.iterrows()
    }
    neg_keys = {
        canonical_pair_key(r["record_a_id"], r["record_b_id"]) for _, r in df.iterrows()
    }
    overlap = len(original_keys & neg_keys)
    if overlap != 0:
        raise ValueError(f"NEGATIVE_CONTROL_INPUT_MISMATCH: overlap with original sample = {overlap}")

    return {
        "path": NEGATIVE_SAMPLE_REL,
        "rows": int(len(df)),
        "unique_pair_id": int(df["pair_id"].nunique()),
        "sha256": file_sha256,
        "documented_prior_sha256": DOCUMENTED_PRIOR_SHA256,
        "sampling_seed": NEGATIVE_CONTROL_SEED,
        "overlap_with_original_142": 0,
        "stratum_distribution": df["negative_control_stratum"].value_counts().astype(int).to_dict(),
    }


def annotate_frozen_negative_control(project_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    sample_verification = verify_frozen_negative_control_sample(project_root)
    sample = pd.read_csv(project_root / NEGATIVE_SAMPLE_REL)
    lookup = load_manifest_lookup(project_root)

    unresolved: list[str] = []
    rows: list[dict[str, Any]] = []

    for _, pair in sample.iterrows():
        rec_a = pair["record_a_id"]
        rec_b = pair["record_b_id"]
        if rec_a not in lookup.index or rec_b not in lookup.index:
            unresolved.extend([x for x in (rec_a, rec_b) if x not in lookup.index])
            continue

        row_a = lookup.loc[rec_a]
        row_b = lookup.loc[rec_b]
        subj_a, bod_a, _ = core_text(row_a["subject_original"], row_a["body_original"])
        subj_b, bod_b, _ = core_text(row_b["subject_original"], row_b["body_original"])

        label, basis, support = annotate_pair(subj_a, bod_a, subj_b, bod_b)
        annotated = pair.to_dict()
        annotated["review_label"] = label
        annotated["review_basis"] = basis

        brands_a = detect_brands(row_a["subject_original"], row_a["body_original"])
        brands_b = detect_brands(row_b["subject_original"], row_b["body_original"])
        annotated["same_brand"] = bool(brands_a & brands_b)
        annotated["generic_overlap_only"] = (
            label == "NOT_RELATED"
            and bool(brands_a & brands_b)
            and "generic" in basis.lower()
        )
        for key, value in support.items():
            if key in annotated:
                continue
            annotated[key] = value
        rows.append(annotated)

    if unresolved:
        raise ValueError(f"Unresolved record IDs during negative-control annotation: {sorted(set(unresolved))}")

    annotated_df = pd.DataFrame(rows)
    integrity = verify_annotation_integrity(sample, annotated_df)
    summary = build_review_summary(sample_verification, annotated_df, integrity)
    return annotated_df, summary


def verify_annotation_integrity(original: pd.DataFrame, annotated: pd.DataFrame) -> dict[str, Any]:
    if len(annotated) != EXPECTED_SAMPLE_ROWS:
        raise ValueError("Annotated row count must remain 102.")
    if annotated["pair_id"].nunique() != EXPECTED_SAMPLE_ROWS:
        raise ValueError("Annotated pair_id values must remain unique.")
    if annotated["review_label"].isna().any() or annotated["review_basis"].fillna("").eq("").any().any():
        raise ValueError("All review_label and review_basis values must be populated.")
    invalid = set(annotated["review_label"].unique()) - ALLOWED_LABELS
    if invalid:
        raise ValueError(f"Invalid review labels: {invalid}")

    immutable_cols = [
        "pair_id",
        "record_a_id",
        "record_b_id",
        "source_a",
        "source_b",
        "similarity_score",
        "similarity_band",
        "source_pair_stratum",
        "negative_control_stratum",
        "pair_role",
    ]
    for col in immutable_cols:
        if not (original[col].astype(str).values == annotated[col].astype(str).values).all():
            raise ValueError(f"Immutable column changed during annotation: {col}")

    return {
        "rows": int(len(annotated)),
        "unique_pair_id": int(annotated["pair_id"].nunique()),
        "missing_review_label": 0,
        "missing_review_basis": 0,
        "allowed_labels_only": True,
    }


def assess_negative_reference_readiness(annotated: pd.DataFrame) -> dict[str, Any]:
    not_related = annotated[annotated["review_label"] == "NOT_RELATED"]
    count = int(len(not_related))
    strata_with_not_related = int(not_related["negative_control_stratum"].nunique()) if count else 0

    sims = not_related["similarity_score"].astype(float) if count else pd.Series(dtype=float)
    has_mid_band = bool(((sims >= 0.20) & (sims <= 0.45)).any()) if count else False
    has_same_brand_not_related = int(
        not_related[not_related["same_brand"] == True].shape[0]  # noqa: E712
    ) if "same_brand" in not_related.columns and count else 0

    reasons: list[str] = []
    if count < 12:
        reasons.append(f"Only {count} NOT_RELATED pairs; fewer than 12 genuine negative references.")
    if strata_with_not_related < 3:
        reasons.append(
            f"NOT_RELATED labels appear in only {strata_with_not_related} sampling strata; need broader stratum coverage."
        )
    if count and not has_mid_band:
        reasons.append("No NOT_RELATED pairs in the 0.20–0.45 similarity band near plausible merge thresholds.")

    status = "READY_FOR_THRESHOLD_ANALYSIS" if not reasons else "STILL_INSUFFICIENT"
    return {
        "status": status,
        "not_related_count": count,
        "not_related_strata_covered": strata_with_not_related,
        "same_brand_not_related_count": has_same_brand_not_related,
        "generic_security_not_related_count": int(
            len(not_related[not_related["negative_control_stratum"] == "generic_security_probe"])
        ) if count else 0,
        "reasoning": (
            "Sufficient genuine NOT_RELATED reference evidence exists across multiple probe strata, "
            "including similarity regions where false merges are most plausible."
            if status == "READY_FOR_THRESHOLD_ANALYSIS"
            else " ".join(reasons)
        ),
        "insufficiency_reasons": reasons,
    }


def build_review_summary(
    sample_verification: dict[str, Any],
    annotated_df: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    label_counts = annotated_df["review_label"].value_counts().astype(int).to_dict()
    by_stratum = (
        annotated_df.groupby(["negative_control_stratum", "review_label"]).size().unstack(fill_value=0).to_dict()
    )
    by_source = (
        annotated_df.groupby(["source_pair_stratum", "review_label"]).size().unstack(fill_value=0).to_dict()
    )
    by_band = (
        annotated_df.groupby(["similarity_band", "review_label"]).size().unstack(fill_value=0).to_dict()
    )

    blind_diag: dict[str, Any] = {}
    for label in ALLOWED_LABELS:
        subset = annotated_df[annotated_df["review_label"] == label]["similarity_score"].astype(float)
        if len(subset):
            blind_diag[label] = {
                "count": int(len(subset)),
                "min_similarity": float(subset.min()),
                "median_similarity": float(subset.median()),
                "max_similarity": float(subset.max()),
            }

    not_related = annotated_df[annotated_df["review_label"] == "NOT_RELATED"]
    same_strong = annotated_df[annotated_df["review_label"] == "SAME_TEMPLATE_STRONG"]
    related = annotated_df[annotated_df["review_label"] == "RELATED_TEMPLATE"]

    relaxed_related = annotated_df[
        (annotated_df["negative_control_stratum"] == "relaxed_blocking_probe")
        & (annotated_df["review_label"].isin(["SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE"]))
    ]

    below_related = annotated_df[
        (annotated_df["negative_control_stratum"] == "below_threshold_random_probe")
        & (annotated_df["review_label"].isin(["SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE"]))
    ]

    readiness = assess_negative_reference_readiness(annotated_df)
    exp02_status = (
        "NEGATIVE_CONTROL_REVIEW_COMPLETE_THRESHOLD_PENDING"
        if readiness["status"] == "READY_FOR_THRESHOLD_ANALYSIS"
        else "NEGATIVE_CONTROL_REVIEW_COMPLETE_MORE_NEGATIVES_REQUIRED"
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "annotation_version": ANNOTATION_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "frozen_negative_control_sample": sample_verification,
        "pairs_successfully_resolved": int(len(annotated_df)),
        "unresolved_record_ids": [],
        "total_pairs": EXPECTED_SAMPLE_ROWS,
        "label_counts": {k: int(label_counts.get(k, 0)) for k in sorted(ALLOWED_LABELS)},
        "label_counts_by_negative_control_stratum": by_stratum,
        "label_counts_by_source_pair_stratum": by_source,
        "label_counts_by_similarity_band": by_band,
        "blind_similarity_diagnostics": blind_diag,
        "quality_audit": {
            "high_similarity_not_related": annotated_df[
                (annotated_df["review_label"] == "NOT_RELATED")
                & (annotated_df["similarity_score"].astype(float) >= 0.35)
            ][["pair_id", "similarity_score", "negative_control_stratum", "review_basis"]].to_dict(orient="records"),
            "low_similarity_same_template_strong": same_strong[
                same_strong["similarity_score"].astype(float) < 0.35
            ][["pair_id", "similarity_score", "negative_control_stratum", "review_basis"]].to_dict(orient="records"),
            "same_brand_not_related": not_related[not_related["same_brand"] == True][  # noqa: E712
                ["pair_id", "similarity_score", "negative_control_stratum", "review_basis"]
            ].to_dict(orient="records") if "same_brand" in not_related.columns else [],
            "generic_security_not_related": not_related[
                not_related["negative_control_stratum"] == "generic_security_probe"
            ][["pair_id", "similarity_score", "review_basis"]].to_dict(orient="records"),
            "relaxed_blocking_related": relaxed_related[
                ["pair_id", "similarity_score", "review_label", "review_basis"]
            ].to_dict(orient="records"),
            "below_threshold_related": below_related[
                ["pair_id", "similarity_score", "review_label", "review_basis"]
            ].to_dict(orient="records"),
            "ambiguous_cases": annotated_df[annotated_df["review_label"] == "AMBIGUOUS"][
                ["pair_id", "similarity_score", "negative_control_stratum", "review_basis"]
            ].to_dict(orient="records"),
        },
        "candidate_generation_findings": {
            "relaxed_blocking_related_pair_count": int(len(relaxed_related)),
            "below_threshold_related_pair_count": int(len(below_related)),
            "implication": (
                "Related template relationships observed among relaxed-blocking and below-threshold probes "
                "indicate that rare-shingle blocking with Jaccard >= 0.30 may miss some leakage-relevant pairs."
                if len(relaxed_related) + len(below_related) > 0
                else "No related-template relationships were identified among below-threshold probes."
            ),
        },
        "negative_reference_evidence": readiness,
        "exp02_status": exp02_status,
        "threshold_selected": None,
        "annotation_integrity": integrity,
    }


def append_methodology_section(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## Negative-control annotation stage" in existing:
        prefix = existing.split("## Negative-control annotation stage")[0].rstrip()
    else:
        prefix = existing.rstrip()

    counts = summary["label_counts"]
    readiness = summary["negative_reference_evidence"]
    section = f"""
## Negative-control annotation stage

A separate 102-pair false-merge probe sample (`negative_control_pair_sample.csv`, seed={NEGATIVE_CONTROL_SEED})
was annotated using the same four-class schema as the primary 142-pair reference set.
Annotation version: `{ANNOTATION_VERSION}`.

### Why a second sample was needed

The primary reference sample contained zero NOT_RELATED labels, preventing defensible false-merge
estimation. Negative-control probes were sampled across lower-similarity, same-brand, boilerplate,
generic-security, relaxed-blocking, and below-threshold regions to obtain independent negative
reference evidence without altering the frozen primary sample.

### Annotation counts

| Label | Count |
|-------|------:|
| SAME_TEMPLATE_STRONG | {counts.get("SAME_TEMPLATE_STRONG", 0)} |
| RELATED_TEMPLATE | {counts.get("RELATED_TEMPLATE", 0)} |
| NOT_RELATED | {counts.get("NOT_RELATED", 0)} |
| AMBIGUOUS | {counts.get("AMBIGUOUS", 0)} |

### Negative-reference readiness

Status: **{readiness["status"]}**

{readiness["reasoning"]}

### Remaining step

Combined threshold validation against the 142-pair primary reference set and this negative-control
annotation set. No final threshold has been selected.
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def update_experiment_summary(project_root: Path, summary: dict[str, Any], annotated_sha256: str) -> None:
    path = project_root / EXPERIMENT_SUMMARY_REL
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    experiment["experiment_version"] = "1.3.0"
    experiment["exp02_status"] = summary["exp02_status"]
    experiment["negative_reference_evidence"] = summary["negative_reference_evidence"]["status"]
    experiment["threshold_selected"] = None
    experiment["negative_control_annotation_stage"] = {
        **summary,
        "annotated_artifact_path": ANNOTATED_REL,
        "annotated_artifact_sha256": annotated_sha256,
    }
    experiment["status_note"] = (
        "Negative-control probe annotation is complete. "
        + summary["negative_reference_evidence"]["reasoning"]
    )
    experiment["remaining_work_before_corpus_v1"] = [
        "Combined threshold validation against primary and negative-control reference annotations",
        "False-merge and false-split analysis under candidate thresholds",
        "Transitive-chaining review under supported thresholds",
        "Select final near-duplicate campaign/template threshold only if empirically supported",
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    if summary["negative_reference_evidence"]["status"] == "STILL_INSUFFICIENT":
        experiment["remaining_work_before_corpus_v1"].insert(
            0, "Design additional negative-reference sampling if combined evidence remains insufficient",
        )
    path.write_text(json.dumps(experiment, indent=2, ensure_ascii=True), encoding="utf-8")


def run_negative_control_annotation_stage(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    annotated_df, summary = annotate_frozen_negative_control(project_root)
    annotated_path = project_root / ANNOTATED_REL
    annotated_df.to_csv(annotated_path, index=False)
    annotated_sha256 = sha256_file(annotated_path)

    summary["annotated_artifact"] = {
        "path": ANNOTATED_REL,
        "rows": int(len(annotated_df)),
        "sha256": annotated_sha256,
    }

    (project_root / SUMMARY_REL).write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    append_methodology_section(project_root, summary)
    update_experiment_summary(project_root, summary, annotated_sha256)
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_negative_control_annotation_stage(root)
    print(
        json.dumps(
            {
                "exp02_status": result["exp02_status"],
                "label_counts": result["label_counts"],
                "negative_reference_evidence": result["negative_reference_evidence"]["status"],
            },
            indent=2,
        )
    )
