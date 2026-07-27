"""EXP_EMAIL_03 — negative-class false-merge probe annotation stage."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import sha256_file
from email_pipeline.experiments.exp02_pair_annotation import (
    content_insufficient,
    core_text,
    html_boilerplate_dominant,
    load_manifest_lookup,
    longest_shared_phrase_words,
    opening_similarity,
)
from email_pipeline.experiments.exp03_negative_control_sampling import (
    ACTUAL_REVIEW_SAMPLE_SHA256,
    CONTROL_SAMPLE_REL,
    DOCUMENTED_PRIOR_REVIEW_SAMPLE_SHA256,
    NEGATIVE_CONTROL_SEED,
    canonical_pair_key,
    write_frozen_control_sample,
)
from email_pipeline.experiments.exp03_negative_leakage import EXPERIMENT_ID, REPORT_DIR_REL
from email_pipeline.experiments.exp03_negative_pair_annotation import (
    ALLOWED_LABELS,
    ANNOTATED_REL as PRIMARY_ANNOTATED_REL,
    AUTOMATED_TEMPLATE_MARKERS,
    GENERIC_BOILERPLATE_ONLY,
    SPAM_TEMPLATE_MARKERS,
    body_similarity,
    count_marker_hits,
)
from email_pipeline.preprocessing import conservative_normalize

ANNOTATION_VERSION = "exp03_negative_control_annotation_v1"
ANNOTATED_REL = f"{REPORT_DIR_REL}/negative_control_pair_annotated_v1.csv"
SUMMARY_REL = f"{REPORT_DIR_REL}/negative_control_review_summary.json"
PRIMARY_ANNOTATION_SUMMARY_REL = f"{REPORT_DIR_REL}/negative_pair_review_summary.json"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"
PRIMARY_ANNOTATED_SHA256 = (
    "63997a2d3c301d58ab1f7eb9e7e22422e592307b55aeeb68108d5022a34c1369"
)

WORKPLACE_GENERIC_MARKERS = (
    "thanks",
    "regards",
    "please let me know",
    "as discussed",
    "forwarded message",
    "original message",
    "strictly confidential",
    "privileged and confidential",
)

MAILING_LIST_MARKERS = (
    "mailing list",
    "unsubscribe",
    "list info",
    "list archive",
    "do not reply",
)


def annotate_negative_control_pair(
    subj_a: str,
    bod_a: str,
    subj_b: str,
    bod_b: str,
    *,
    subtype_a: str,
    subtype_b: str,
) -> tuple[str, str, dict[str, Any]]:
    """Content review tuned for false-merge hard-negative probes."""
    support: dict[str, Any] = {
        "same_subject_pattern": False,
        "shared_distinctive_phrase": False,
        "same_paragraph_structure": False,
        "automated_template_detected": False,
        "spam_template_detected": False,
        "generic_overlap_only": False,
        "content_insufficient": False,
        "negative_label_semantic_conflict": False,
    }

    if content_insufficient(subj_a, bod_a, subj_b, bod_b):
        support["content_insufficient"] = True
        return (
            "AMBIGUOUS",
            "Combined subject and body provide limited substantive content for a reliable leakage-relationship judgment.",
            support,
        )

    combined_a = f"{subj_a}\n{bod_a}".strip()
    combined_b = f"{subj_b}\n{bod_b}".strip()
    norm_subj_a = conservative_normalize(subj_a)
    norm_subj_b = conservative_normalize(subj_b)

    if bod_a and bod_b and bod_a == bod_b:
        support["same_paragraph_structure"] = True
        if norm_subj_a == norm_subj_b:
            support["same_subject_pattern"] = True
        label = "SAME_CONTENT_OR_TEMPLATE_STRONG"
        if subtype_a != subtype_b:
            support["negative_label_semantic_conflict"] = True
        return (
            label,
            "Normalized bodies are identical; differences are limited to subject tokens or minor formatting.",
            support,
        )

    shared_phrase = longest_shared_phrase_words(bod_a, bod_b, min_words=8)
    if shared_phrase >= 8:
        support["shared_distinctive_phrase"] = True
    if norm_subj_a and norm_subj_a == norm_subj_b:
        support["same_subject_pattern"] = True

    open_sim = opening_similarity(bod_a, bod_b)
    body_sim = body_similarity(bod_a, bod_b)
    auto_hits = count_marker_hits(combined_a, AUTOMATED_TEMPLATE_MARKERS) + count_marker_hits(
        combined_b, AUTOMATED_TEMPLATE_MARKERS
    )
    spam_hits = count_marker_hits(combined_a, SPAM_TEMPLATE_MARKERS) + count_marker_hits(
        combined_b, SPAM_TEMPLATE_MARKERS
    )
    if auto_hits >= 2:
        support["automated_template_detected"] = True
    if spam_hits >= 2:
        support["spam_template_detected"] = True

    for marker_check, basis in (
        (
            "mailing list memberships reminder" in combined_a
            and "mailing list memberships reminder" in combined_b,
            "Same mailing-list reminder template with list-name or URL substitutions only.",
        ),
        (
            "start date :" in combined_a
            and "start date :" in combined_b
            and "hourahead hour :" in combined_a
            and "hourahead hour :" in combined_b,
            "Same automated scheduling-log template with date or hour token substitutions.",
        ),
        (
            "this message was created automatically by mail delivery software" in combined_a
            and "this message was created automatically by mail delivery software" in combined_b,
            "Same mail-delivery delay notification template with queue timing substitutions.",
        ),
    ):
        if marker_check:
            support["automated_template_detected"] = True
            label = "SAME_CONTENT_OR_TEMPLATE_STRONG"
            if subtype_a != subtype_b:
                support["negative_label_semantic_conflict"] = True
            return label, basis, support

    generic_a = count_marker_hits(combined_a, GENERIC_BOILERPLATE_ONLY)
    generic_b = count_marker_hits(combined_b, GENERIC_BOILERPLATE_ONLY)
    workplace_a = count_marker_hits(combined_a, WORKPLACE_GENERIC_MARKERS)
    workplace_b = count_marker_hits(combined_b, WORKPLACE_GENERIC_MARKERS)
    mailing_a = count_marker_hits(combined_a, MAILING_LIST_MARKERS)
    mailing_b = count_marker_hits(combined_b, MAILING_LIST_MARKERS)

    if html_boilerplate_dominant(bod_a, bod_b) and body_sim < 0.60 and shared_phrase < 10:
        support["generic_overlap_only"] = True
        return (
            "NOT_RELATED",
            "Overlap is dominated by HTML wrappers or boilerplate; substantive message bodies differ.",
            support,
        )

    if (
        (generic_a >= 2 and generic_b >= 2)
        or (mailing_a >= 2 and mailing_b >= 2)
        or (workplace_a >= 2 and workplace_b >= 2 and body_sim < 0.55)
    ) and shared_phrase < 8 and body_sim < 0.58 and not support["automated_template_detected"]:
        support["generic_overlap_only"] = True
        return (
            "NOT_RELATED",
            "Shared generic email vocabulary, footer, signature, or workplace phrasing only; no distinctive repeated message skeleton.",
            support,
        )

    if (
        subtype_a == "HAM"
        and subtype_b == "HAM"
        and norm_subj_a != norm_subj_b
        and body_sim < 0.62
        and shared_phrase < 9
        and not support["automated_template_detected"]
    ):
        return (
            "NOT_RELATED",
            "Independent legitimate messages from the same source; shared organizational vocabulary does not establish template identity.",
            support,
        )

    if (
        subtype_a == "SPAM"
        and subtype_b == "SPAM"
        and norm_subj_a != norm_subj_b
        and body_sim < 0.48
        and shared_phrase < 8
        and not support["spam_template_detected"]
    ):
        return (
            "NOT_RELATED",
            "Independent spam advertisements with different subjects and bodies; overlap limited to generic promotional language.",
            support,
        )

    if norm_subj_a != norm_subj_b and body_sim < 0.40 and shared_phrase < 7:
        return (
            "NOT_RELATED",
            "Different subjects and low body overlap; similarity does not reflect a shared template skeleton.",
            support,
        )

    if norm_subj_a == norm_subj_b and body_sim < 0.45 and not support["automated_template_detected"]:
        if body_sim < 0.32:
            return (
                "NOT_RELATED",
                "Shared subject branding or header text only; central message bodies are independently composed.",
                support,
            )
        return (
            "RELATED_CONTENT_OR_TEMPLATE",
            "Shared subject/header structure suggests a related message family, but bodies are not sufficiently identical for STRONG.",
            support,
        )

    if norm_subj_a != norm_subj_b and body_sim < 0.38 and not support["automated_template_detected"]:
        if not support["spam_template_detected"] or body_sim < 0.30:
            return (
                "NOT_RELATED",
                "Different subjects with limited body overlap; similarity reflects generic source vocabulary rather than template identity.",
                support,
            )

    if (
        body_sim >= 0.88
        or (open_sim >= 0.92 and shared_phrase >= 10 and body_sim >= 0.60)
        or (norm_subj_a == norm_subj_b and body_sim >= 0.78 and shared_phrase >= 8)
        or (shared_phrase >= 14 and body_sim >= 0.72)
    ):
        support["same_paragraph_structure"] = True
        label = "SAME_CONTENT_OR_TEMPLATE_STRONG"
        if subtype_a != subtype_b and body_sim >= 0.70:
            support["negative_label_semantic_conflict"] = True
        return (
            label,
            "Near-identical message skeleton with substitutions limited to URLs, dates, names, or minor wording edits.",
            support,
        )

    if (
        support["spam_template_detected"]
        and body_sim >= 0.62
        and shared_phrase >= 8
    ) or (
        support["automated_template_detected"]
        and body_sim >= 0.58
        and shared_phrase >= 8
    ) or (
        0.50 <= body_sim < 0.88
        and shared_phrase >= 8
        and open_sim >= 0.65
    ):
        return (
            "RELATED_CONTENT_OR_TEMPLATE",
            "Shared notification, newsletter, or spam-campaign skeleton with meaningful content differences.",
            support,
        )

    if body_sim < 0.42 and shared_phrase < 7 and open_sim < 0.58:
        return (
            "NOT_RELATED",
            "Different narratives and paragraph structures; overlap limited to generic source, topic, or formatting vocabulary.",
            support,
        )

    if norm_subj_a != norm_subj_b and body_sim < 0.52 and shared_phrase < 7:
        return (
            "NOT_RELATED",
            "Different subjects and central message content; similarity does not reflect a shared template skeleton.",
            support,
        )

    if 0.42 <= body_sim < 0.58 and shared_phrase >= 5:
        if (
            norm_subj_a != norm_subj_b
            and body_sim < 0.52
            and shared_phrase < 7
            and not support["automated_template_detected"]
            and not support["spam_template_detected"]
        ):
            return (
                "NOT_RELATED",
                "Different subjects and message bodies; overlap limited to generic workplace, topic, or source vocabulary.",
                support,
            )
        return (
            "AMBIGUOUS",
            "Partial shared fragments present, but evidence is insufficient to distinguish related template family from generic overlap.",
            support,
        )

    if body_sim >= 0.58 or shared_phrase >= 7:
        if (
            norm_subj_a != norm_subj_b
            and body_sim < 0.55
            and shared_phrase < 7
            and not support["automated_template_detected"]
            and not support["spam_template_detected"]
        ):
            return (
                "NOT_RELATED",
                "Different subjects and message bodies; similarity driven by generic overlap rather than a shared template skeleton.",
                support,
            )
        return (
            "AMBIGUOUS",
            "Mixed structural evidence; relationship between independent messages and shared boilerplate remains uncertain.",
            support,
        )

    return (
        "NOT_RELATED",
        "No sustained shared distinctive content or repeated message skeleton beyond generic overlap.",
        support,
    )


def verify_existing_primary_evidence(project_root: Path) -> dict[str, Any]:
    sample_path = project_root / "reports/email_preprocessing/experiments/exp03_negative_leakage/negative_pair_review_sample.csv"
    annotated_path = project_root / PRIMARY_ANNOTATED_REL
    sample_sha = sha256_file(sample_path)
    annotated_sha = sha256_file(annotated_path)
    if sample_sha != ACTUAL_REVIEW_SAMPLE_SHA256:
        raise ValueError(
            f"Primary review sample SHA mismatch: expected {ACTUAL_REVIEW_SAMPLE_SHA256}, got {sample_sha}"
        )
    if annotated_sha != PRIMARY_ANNOTATED_SHA256:
        raise ValueError(
            f"Primary annotated artifact SHA mismatch: expected {PRIMARY_ANNOTATED_SHA256}, got {annotated_sha}"
        )
    annotated = pd.read_csv(annotated_path)
    counts = annotated["review_label"].value_counts().astype(int).to_dict()
    expected = {
        "SAME_CONTENT_OR_TEMPLATE_STRONG": 116,
        "RELATED_CONTENT_OR_TEMPLATE": 12,
        "NOT_RELATED": 1,
        "AMBIGUOUS": 21,
    }
    for label, value in expected.items():
        if counts.get(label, 0) != value:
            raise ValueError(f"Primary annotation count mismatch for {label}: expected {value}, got {counts.get(label, 0)}")
    return {
        "review_sample_sha256": sample_sha,
        "annotated_sha256": annotated_sha,
        "documented_prior_review_sample_sha256": DOCUMENTED_PRIOR_REVIEW_SAMPLE_SHA256,
        "label_counts": expected,
    }


def verify_frozen_control_sample(project_root: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    path = project_root / CONTROL_SAMPLE_REL
    if not path.exists():
        raise FileNotFoundError(f"Frozen control sample not found: {CONTROL_SAMPLE_REL}")
    df = pd.read_csv(path)
    file_sha = sha256_file(path)
    if expected_sha256 and file_sha != expected_sha256:
        raise ValueError(
            f"NEGATIVE_CONTROL_SAMPLE_MISMATCH: expected {expected_sha256}, got {file_sha}"
        )
    if df["pair_id"].nunique() != len(df):
        raise ValueError("Control sample pair_id values must be unique.")
    empty_labels = df["review_label"].fillna("").astype(str).str.strip().eq("").all()
    empty_basis = df["review_basis"].fillna("").astype(str).str.strip().eq("").all()
    if not empty_labels or not empty_basis:
        raise ValueError("Frozen control sample must have empty review fields.")

    original = pd.read_csv(
        project_root / "reports/email_preprocessing/experiments/exp03_negative_leakage/negative_pair_review_sample.csv"
    )
    original_keys = {
        canonical_pair_key(row["email_id_a"], row["email_id_b"]) for _, row in original.iterrows()
    }
    control_keys = {
        canonical_pair_key(row["record_a_id"], row["record_b_id"]) for _, row in df.iterrows()
    }
    overlap = len(original_keys & control_keys)
    if overlap:
        raise ValueError(f"Control sample overlaps primary review sample by {overlap} pairs.")

    return {
        "path": CONTROL_SAMPLE_REL,
        "rows": int(len(df)),
        "unique_pair_id": int(df["pair_id"].nunique()),
        "sha256": file_sha,
        "sampling_seed": NEGATIVE_CONTROL_SEED,
        "overlap_with_primary_150": 0,
        "stratum_distribution": df["sampling_stratum"].value_counts().astype(int).to_dict(),
    }


def annotate_frozen_control_sample(project_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    primary_evidence = verify_existing_primary_evidence(project_root)
    sample_verification = verify_frozen_control_sample(project_root)
    sample = pd.read_csv(project_root / CONTROL_SAMPLE_REL)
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
        subtype_a = str(pair["subtype_a"])
        subtype_b = str(pair["subtype_b"])

        label, basis, support = annotate_negative_control_pair(
            subj_a,
            bod_a,
            subj_b,
            bod_b,
            subtype_a=subtype_a,
            subtype_b=subtype_b,
        )

        annotated = pair.to_dict()
        annotated["review_label"] = label
        annotated["review_basis"] = basis
        for key, value in support.items():
            annotated[key] = value
        rows.append(annotated)

    if unresolved:
        raise ValueError(f"Unresolved record IDs during control annotation: {sorted(set(unresolved))}")

    annotated_df = pd.DataFrame(rows)
    integrity = verify_annotation_integrity(sample, annotated_df)
    summary = build_review_summary(primary_evidence, sample_verification, annotated_df, integrity)
    return annotated_df, summary


def verify_annotation_integrity(original: pd.DataFrame, annotated: pd.DataFrame) -> dict[str, Any]:
    if len(annotated) != len(original):
        raise ValueError("Annotated row count must match frozen control sample.")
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
        "subtype_a",
        "subtype_b",
        "similarity",
        "similarity_band",
        "sampling_stratum",
        "subtype_pair",
        "source_scope",
        "source_pair",
    ]
    for col in immutable_cols:
        if col in original.columns and col in annotated.columns:
            if not (original[col].astype(str).values == annotated[col].astype(str).values).all():
                raise ValueError(f"Immutable column changed during annotation: {col}")

    return {
        "rows": int(len(annotated)),
        "unique_pair_id": int(annotated["pair_id"].nunique()),
        "missing_review_label": 0,
        "missing_review_basis": 0,
        "allowed_labels_only": True,
    }


def assess_combined_negative_reference_adequacy(
    primary_counts: dict[str, int],
    control_annotated: pd.DataFrame,
) -> dict[str, Any]:
    control_not_related = control_annotated[
        control_annotated["review_label"] == "NOT_RELATED"
    ]
    combined_not_related = int(primary_counts.get("NOT_RELATED", 0) + len(control_not_related))
    combined_strong = int(
        primary_counts.get("SAME_CONTENT_OR_TEMPLATE_STRONG", 0)
        + (control_annotated["review_label"] == "SAME_CONTENT_OR_TEMPLATE_STRONG").sum()
    )
    combined_related = int(
        primary_counts.get("RELATED_CONTENT_OR_TEMPLATE", 0)
        + (control_annotated["review_label"] == "RELATED_CONTENT_OR_TEMPLATE").sum()
    )

    sims = control_not_related["similarity"].astype(float) if len(control_not_related) else pd.Series(dtype=float)
    strata_with_not_related = int(control_not_related["sampling_stratum"].nunique()) if len(control_not_related) else 0
    has_mid_band = bool(((sims >= 0.20) & (sims <= 0.45)).any()) if len(control_not_related) else False
    has_high_sim_not_related = bool((sims >= 0.35).any()) if len(control_not_related) else False

    reasons: list[str] = []
    if combined_not_related < 12:
        reasons.append(
            f"Combined NOT_RELATED count is {combined_not_related}; fewer than 12 genuine unrelated references."
        )
    if len(control_not_related) < 8:
        reasons.append(
            f"Control sample contains only {len(control_not_related)} NOT_RELATED pairs; hard-negative coverage remains thin."
        )
    if strata_with_not_related < 4:
        reasons.append(
            f"NOT_RELATED labels appear in only {strata_with_not_related} control strata; broader stratum coverage is needed."
        )
    if len(control_not_related) and not has_mid_band:
        reasons.append(
            "No control NOT_RELATED pairs in the 0.20–0.45 similarity band near plausible merge thresholds."
        )
    if combined_strong < 50:
        reasons.append("Combined STRONG reference count remains low for false-split estimation.")

    status = "READY_FOR_THRESHOLD_ANALYSIS" if not reasons else "INSUFFICIENT"
    return {
        "status": status,
        "combined_not_related_count": combined_not_related,
        "combined_strong_count": combined_strong,
        "combined_related_count": combined_related,
        "combined_ambiguous_count": int(
            primary_counts.get("AMBIGUOUS", 0)
            + (control_annotated["review_label"] == "AMBIGUOUS").sum()
        ),
        "control_not_related_count": int(len(control_not_related)),
        "control_not_related_strata_covered": strata_with_not_related,
        "control_not_related_similarity_min": float(sims.min()) if len(sims) else None,
        "control_not_related_similarity_median": float(sims.median()) if len(sims) else None,
        "control_not_related_similarity_max": float(sims.max()) if len(sims) else None,
        "has_mid_band_not_related_in_control": has_mid_band,
        "has_high_similarity_not_related_in_control": has_high_sim_not_related,
        "reasoning": (
            "Combined primary and control reference annotations now provide sufficient genuine NOT_RELATED "
            "evidence across multiple hard-negative strata and similarity regions, alongside retained STRONG "
            "and RELATED references for false-split estimation."
            if status == "READY_FOR_THRESHOLD_ANALYSIS"
            else " ".join(reasons)
        ),
        "insufficiency_reasons": reasons,
    }


def build_review_summary(
    primary_evidence: dict[str, Any],
    sample_verification: dict[str, Any],
    annotated_df: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    label_counts = annotated_df["review_label"].value_counts().astype(int).to_dict()
    by_stratum = (
        annotated_df.groupby(["sampling_stratum", "review_label"]).size().unstack(fill_value=0).to_dict()
    )
    by_subtype = (
        annotated_df.groupby(["subtype_pair", "review_label"]).size().unstack(fill_value=0).to_dict()
    )
    by_scope = (
        annotated_df.groupby(["source_scope", "review_label"]).size().unstack(fill_value=0).to_dict()
    )
    by_band = (
        annotated_df.groupby(["similarity_band", "review_label"]).size().unstack(fill_value=0).to_dict()
    )

    blind_diag: dict[str, Any] = {}
    for label in ALLOWED_LABELS:
        subset = annotated_df[annotated_df["review_label"] == label]["similarity"].astype(float)
        if len(subset):
            blind_diag[label] = {
                "count": int(len(subset)),
                "min_similarity": float(subset.min()),
                "median_similarity": float(subset.median()),
                "max_similarity": float(subset.max()),
            }

    not_related = annotated_df[annotated_df["review_label"] == "NOT_RELATED"]
    strong = annotated_df[annotated_df["review_label"] == "SAME_CONTENT_OR_TEMPLATE_STRONG"]
    semantic_conflicts = annotated_df[annotated_df["negative_label_semantic_conflict"] == True]  # noqa: E712

    adequacy = assess_combined_negative_reference_adequacy(
        primary_evidence["label_counts"], annotated_df
    )
    exp03_status = (
        "NEGATIVE_CONTROL_REVIEW_COMPLETE_THRESHOLD_PENDING"
        if adequacy["status"] == "READY_FOR_THRESHOLD_ANALYSIS"
        else "NEGATIVE_CONTROL_EVIDENCE_INSUFFICIENT"
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "annotation_version": ANNOTATION_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "primary_reference_evidence": primary_evidence,
        "frozen_control_sample": sample_verification,
        "pairs_successfully_resolved": int(len(annotated_df)),
        "unresolved_record_ids": [],
        "total_pairs": int(len(annotated_df)),
        "sampling_seed": NEGATIVE_CONTROL_SEED,
        "label_counts": {k: int(label_counts.get(k, 0)) for k in sorted(ALLOWED_LABELS)},
        "label_counts_by_sampling_stratum": by_stratum,
        "label_counts_by_subtype_pair": by_subtype,
        "label_counts_by_source_scope": by_scope,
        "label_counts_by_similarity_band": by_band,
        "blind_similarity_diagnostics": blind_diag,
        "not_related_similarity_distribution": blind_diag.get("NOT_RELATED"),
        "strong_similarity_distribution": blind_diag.get("SAME_CONTENT_OR_TEMPLATE_STRONG"),
        "highest_similarity_not_related_examples": not_related.sort_values(
            "similarity", ascending=False
        )[["pair_id", "similarity", "sampling_stratum", "review_basis"]].head(10).to_dict(
            orient="records"
        ),
        "lowest_similarity_strong_examples": strong.sort_values("similarity").head(10)[
            ["pair_id", "similarity", "sampling_stratum", "review_basis"]
        ].to_dict(orient="records"),
        "ham_spam_conflict_diagnostics": {
            "ham_spam_pair_count_in_control_sample": int(
                (annotated_df["subtype_pair"] == "HAM_SPAM").sum()
            ),
            "negative_label_semantic_conflict_count": int(len(semantic_conflicts)),
            "pairs": semantic_conflicts[
                [
                    "pair_id",
                    "similarity",
                    "review_label",
                    "review_basis",
                    "subtype_a",
                    "subtype_b",
                ]
            ].to_dict(orient="records"),
        },
        "combined_reference_evidence": {
            "primary_150_label_counts": primary_evidence["label_counts"],
            "control_label_counts": {k: int(label_counts.get(k, 0)) for k in sorted(ALLOWED_LABELS)},
            "combined_label_counts": {
                "SAME_CONTENT_OR_TEMPLATE_STRONG": adequacy["combined_strong_count"],
                "RELATED_CONTENT_OR_TEMPLATE": adequacy["combined_related_count"],
                "NOT_RELATED": adequacy["combined_not_related_count"],
                "AMBIGUOUS": adequacy["combined_ambiguous_count"],
            },
        },
        "negative_reference_evidence": adequacy,
        "quality_audit": {
            "high_similarity_not_related": annotated_df[
                (annotated_df["review_label"] == "NOT_RELATED")
                & (annotated_df["similarity"].astype(float) >= 0.35)
            ][["pair_id", "similarity", "sampling_stratum", "review_basis"]].to_dict(orient="records"),
            "ambiguous_cases": annotated_df[annotated_df["review_label"] == "AMBIGUOUS"][
                ["pair_id", "similarity", "similarity_band", "sampling_stratum", "review_basis"]
            ].to_dict(orient="records"),
        },
        "threshold_selected": None,
        "exp03_status": exp03_status,
        "annotation_integrity": integrity,
    }


def append_methodology_section(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## Negative-control reference design and annotation" in existing:
        prefix = existing.split("## Negative-control reference design and annotation")[0].rstrip()
    else:
        prefix = existing.rstrip()

    counts = summary["label_counts"]
    adequacy = summary["negative_reference_evidence"]
    section = f"""
## Negative-control reference design and annotation

The primary 150-pair reference sample contained only one NOT_RELATED label, which is insufficient
for defensible false-merge estimation. A separate deterministic false-merge probe sample
(`negative_control_pair_sample.csv`, seed={NEGATIVE_CONTROL_SEED}) was constructed across
lower-boundary, same-source, same-subtype, boilerplate, same-theme, cross-source, HAM/SPAM conflict,
and relaxed-blocking strata without overlap with the frozen primary sample.

Historical SHA provenance for the primary review sample is preserved:
documented prior SHA `{DOCUMENTED_PRIOR_REVIEW_SAMPLE_SHA256}`; on-disk artifact used by the
completed primary annotation stage `{ACTUAL_REVIEW_SAMPLE_SHA256}`.

Annotation version: `{ANNOTATION_VERSION}`.

| Label | Count |
|-------|------:|
| SAME_CONTENT_OR_TEMPLATE_STRONG | {counts.get("SAME_CONTENT_OR_TEMPLATE_STRONG", 0)} |
| RELATED_CONTENT_OR_TEMPLATE | {counts.get("RELATED_CONTENT_OR_TEMPLATE", 0)} |
| NOT_RELATED | {counts.get("NOT_RELATED", 0)} |
| AMBIGUOUS | {counts.get("AMBIGUOUS", 0)} |

Combined negative reference adequacy: **{adequacy["status"]}**.

No negative leakage threshold was selected.

### Next gate

Combined threshold validation against primary and control reference annotations.
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def update_experiment_summary(
    project_root: Path,
    summary: dict[str, Any],
    control_sample_sha256: str,
    annotated_sha256: str,
) -> None:
    path = project_root / EXPERIMENT_SUMMARY_REL
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    experiment["experiment_version"] = "1.2.0"
    experiment["exp03_status"] = summary["exp03_status"]
    experiment["negative_leakage_threshold_selected"] = None
    experiment["negative_reference_evidence"] = summary["negative_reference_evidence"]["status"]
    experiment["negative_control_annotation_stage"] = {
        **summary,
        "control_sample_path": CONTROL_SAMPLE_REL,
        "control_sample_sha256": control_sample_sha256,
        "annotated_control_path": ANNOTATED_REL,
        "annotated_control_sha256": annotated_sha256,
    }
    experiment["review_sample_sha_provenance"] = {
        "documented_prior_sha256": DOCUMENTED_PRIOR_REVIEW_SAMPLE_SHA256,
        "actual_on_disk_sha256_used_by_primary_annotation": ACTUAL_REVIEW_SAMPLE_SHA256,
    }
    experiment["status_note"] = (
        "Negative-control reference annotation is complete. Combined reference evidence is "
        f"{summary['negative_reference_evidence']['status'].lower().replace('_', ' ')}. "
        "Threshold validation remains pending."
    )
    experiment["remaining_work_before_corpus_v1"] = [
        "Combined negative leakage threshold validation against primary and control reference annotations",
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Construct production negative leakage groups only if threshold is empirically supported",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    path.write_text(json.dumps(experiment, indent=2, ensure_ascii=True), encoding="utf-8")


def run_negative_control_review_stage(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    sample_info = write_frozen_control_sample(project_root)
    control_sample_sha = sample_info["sha256"]

    annotated_path = project_root / ANNOTATED_REL
    if annotated_path.exists():
        annotated_df = pd.read_csv(annotated_path)
        sample_verification = verify_frozen_control_sample(project_root, control_sample_sha)
        primary_evidence = verify_existing_primary_evidence(project_root)
        integrity = verify_annotation_integrity(
            pd.read_csv(project_root / CONTROL_SAMPLE_REL), annotated_df
        )
        summary = build_review_summary(primary_evidence, sample_verification, annotated_df, integrity)
        annotated_sha = sha256_file(annotated_path)
    else:
        annotated_df, summary = annotate_frozen_control_sample(project_root)
        annotated_df.to_csv(annotated_path, index=False)
        annotated_sha = sha256_file(annotated_path)
        control_sample_sha = summary["frozen_control_sample"]["sha256"]

    summary["control_sample"] = {
        "path": CONTROL_SAMPLE_REL,
        "rows": int(len(pd.read_csv(project_root / CONTROL_SAMPLE_REL))),
        "sha256": control_sample_sha,
    }
    summary["annotated_control_artifact"] = {
        "path": ANNOTATED_REL,
        "rows": int(len(annotated_df)),
        "sha256": annotated_sha,
    }

    (project_root / SUMMARY_REL).write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    append_methodology_section(project_root, summary)
    update_experiment_summary(project_root, summary, control_sample_sha, annotated_sha)
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_negative_control_review_stage(root)
    print(
        json.dumps(
            {
                "exp03_status": result["exp03_status"],
                "negative_reference_evidence": result["negative_reference_evidence"]["status"],
                "label_counts": result["label_counts"],
            },
            indent=2,
        )
    )
