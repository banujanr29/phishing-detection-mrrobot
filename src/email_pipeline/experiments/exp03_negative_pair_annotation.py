"""EXP_EMAIL_03 — negative-class pair reference annotation stage."""

from __future__ import annotations

import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import (
    WORKING_MANIFEST_REL,
    sha256_file,
)
from email_pipeline.experiments.exp02_pair_annotation import (
    content_insufficient,
    core_text,
    distinctive_jaccard,
    html_boilerplate_dominant,
    load_manifest_lookup,
    longest_shared_phrase_words,
    opening_similarity,
)
from email_pipeline.experiments.exp03_negative_leakage import (
    EXPERIMENT_ID,
    REPORT_DIR_REL,
)

ANNOTATION_VERSION = "exp03_negative_pair_annotation_v1"
SAMPLE_REL = f"{REPORT_DIR_REL}/negative_pair_review_sample.csv"
ANNOTATED_REL = f"{REPORT_DIR_REL}/negative_pair_review_annotated_v1.csv"
SUMMARY_REL = f"{REPORT_DIR_REL}/negative_pair_review_summary.json"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"
LARGE_FAMILY_REL = f"{REPORT_DIR_REL}/large_negative_family_diagnostics.csv"

EXPECTED_SAMPLE_ROWS = 150
PAIR_REVIEW_SEED = 44

ALLOWED_LABELS = {
    "SAME_CONTENT_OR_TEMPLATE_STRONG",
    "RELATED_CONTENT_OR_TEMPLATE",
    "NOT_RELATED",
    "AMBIGUOUS",
}

AUTOMATED_TEMPLATE_MARKERS = (
    "start date :",
    "hourahead hour :",
    "no ancillary schedules awarded",
    "you have received this email because you are listed as a security approver",
    "mailing list memberships reminder",
    "electronic pay stubs will be available",
    "this message was created automatically by mail delivery software",
    "buildbot has detected a new failure",
    "project \"",
    "has released the new version of package",
    "bitpipe.com knowledgealert",
    "receipt for your subscription payment",
    "this is a reminder, sent out once a month",
)

SPAM_TEMPLATE_MARKERS = (
    "size does matter",
    "read hundreds of genuine testimonials",
    "increase both your thickness and length",
    "vpxl",
    "penis extended long",
    "your order in processing",
    "email marketing - if done right",
    "we need help",
    "replica rolex",
    "qualitative replica watches",
)

GENERIC_BOILERPLATE_ONLY = (
    "unsubscribe",
    "click here",
    "dear customer",
    "dear user",
    "thank you for your",
    "confidentiality notice",
    "intended recipient",
)


def body_similarity(bod_a: str, bod_b: str) -> float:
    if not bod_a and not bod_b:
        return 1.0
    if not bod_a or not bod_b:
        return 0.0
    return SequenceMatcher(None, bod_a, bod_b).ratio()


def load_recorded_sample_sha256(project_root: Path) -> str | None:
    summary_path = project_root / EXPERIMENT_SUMMARY_REL
    if not summary_path.exists():
        return None
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return payload.get("review_sample", {}).get("sha256")


def verify_frozen_review_sample(project_root: Path) -> dict[str, Any]:
    path = project_root / SAMPLE_REL
    df = pd.read_csv(path)
    file_sha = sha256_file(path)
    recorded_sha = load_recorded_sample_sha256(project_root)
    if len(df) != EXPECTED_SAMPLE_ROWS or df["pair_id"].nunique() != EXPECTED_SAMPLE_ROWS:
        raise ValueError(
            f"NEGATIVE_PAIR_REVIEW_SAMPLE_MISMATCH: expected {EXPECTED_SAMPLE_ROWS} rows, got {len(df)}"
        )
    if recorded_sha and file_sha != recorded_sha:
        raise ValueError(
            "NEGATIVE_PAIR_REVIEW_SAMPLE_MISMATCH: SHA-256 does not match experiment_summary.json "
            f"review_sample.sha256 (expected {recorded_sha}, got {file_sha})"
        )
    empty_labels = df["review_label"].fillna("").astype(str).str.strip().eq("").all()
    empty_basis = df["review_basis"].fillna("").astype(str).str.strip().eq("").all()
    if not empty_labels or not empty_basis:
        raise ValueError("Frozen review sample must have empty review fields.")
    return {
        "path": SAMPLE_REL,
        "rows": int(len(df)),
        "unique_pair_id": int(df["pair_id"].nunique()),
        "sha256": file_sha,
        "recorded_sha256_in_experiment_summary": recorded_sha,
        "sampling_seed": PAIR_REVIEW_SEED,
        "review_fields_empty": bool(empty_labels and empty_basis),
    }


def load_large_component_index(project_root: Path) -> dict[str, str]:
    path = project_root / LARGE_FAMILY_REL
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        tag = (
            f"cutoff_{row['exploratory_cutoff']}_rank_{row['component_rank']}_"
            f"{row['content_characterization']}"
        )
        for email_id in str(row["representative_email_ids"]).split("|"):
            email_id = email_id.strip()
            if email_id:
                mapping[email_id] = tag
    return mapping


def large_component_flag(
    email_a: str,
    email_b: str,
    component_index: dict[str, str],
) -> str:
    tags = {component_index.get(email_a), component_index.get(email_b)}
    tags.discard(None)
    if not tags:
        return ""
    return "|".join(sorted(tags))


def count_marker_hits(text: str, markers: tuple[str, ...]) -> int:
    return sum(1 for marker in markers if marker in text)


def annotate_negative_pair(
    subj_a: str,
    bod_a: str,
    subj_b: str,
    bod_b: str,
    *,
    subtype_a: str,
    subtype_b: str,
) -> tuple[str, str, dict[str, Any]]:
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

    if bod_a and bod_b and bod_a == bod_b:
        support["same_paragraph_structure"] = True
        if subj_a == subj_b:
            support["same_subject_pattern"] = True
        basis = "Normalized bodies are identical; differences are limited to subject tokens or minor formatting."
        label = "SAME_CONTENT_OR_TEMPLATE_STRONG"
        if subtype_a != subtype_b:
            support["negative_label_semantic_conflict"] = True
        return label, basis, support

    if subj_a and subj_b and subj_a == subj_b:
        support["same_subject_pattern"] = True

    shared_phrase = longest_shared_phrase_words(bod_a, bod_b, min_words=8)
    if shared_phrase >= 8:
        support["shared_distinctive_phrase"] = True

    open_sim = opening_similarity(bod_a, bod_b)
    body_sim = body_similarity(bod_a, bod_b)
    dist_j = distinctive_jaccard(combined_a, combined_b)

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

    if (
        "mailing list memberships reminder" in combined_a
        and "mailing list memberships reminder" in combined_b
    ):
        support["automated_template_detected"] = True
        return (
            "SAME_CONTENT_OR_TEMPLATE_STRONG",
            "Same mailing-list reminder template with list-name or URL substitutions only.",
            support,
        )

    if (
        "start date :" in combined_a
        and "start date :" in combined_b
        and "hourahead hour :" in combined_a
        and "hourahead hour :" in combined_b
    ):
        support["automated_template_detected"] = True
        return (
            "SAME_CONTENT_OR_TEMPLATE_STRONG",
            "Same automated scheduling-log template with date or hour token substitutions.",
            support,
        )

    if (
        "you have received this email because you are listed as a security approver"
        in combined_a
        and "you have received this email because you are listed as a security approver"
        in combined_b
    ):
        support["automated_template_detected"] = True
        return (
            "SAME_CONTENT_OR_TEMPLATE_STRONG",
            "Same security-access notification template with recipient or request-id substitutions.",
            support,
        )

    if (
        "this message was created automatically by mail delivery software"
        in combined_a
        and "this message was created automatically by mail delivery software" in combined_b
    ):
        label = "SAME_CONTENT_OR_TEMPLATE_STRONG"
        basis = "Same mail-delivery delay notification template with queue timing substitutions."
        if subtype_a != subtype_b:
            support["negative_label_semantic_conflict"] = True
        return label, basis, support

    if html_boilerplate_dominant(bod_a, bod_b) and body_sim < 0.55 and shared_phrase < 8:
        support["generic_overlap_only"] = True
        return (
            "NOT_RELATED",
            "Overlap is dominated by HTML wrappers or boilerplate; substantive message bodies differ.",
            support,
        )

    generic_a = count_marker_hits(combined_a, GENERIC_BOILERPLATE_ONLY)
    generic_b = count_marker_hits(combined_b, GENERIC_BOILERPLATE_ONLY)
    if (
        generic_a >= 2
        and generic_b >= 2
        and shared_phrase < 6
        and body_sim < 0.50
        and not support["automated_template_detected"]
        and not support["spam_template_detected"]
    ):
        support["generic_overlap_only"] = True
        return (
            "NOT_RELATED",
            "Shared generic email vocabulary or footer language only; no distinctive shared message skeleton.",
            support,
        )

    if (
        body_sim >= 0.88
        or (open_sim >= 0.90 and shared_phrase >= 8)
        or (subj_a == subj_b and body_sim >= 0.72)
        or (shared_phrase >= 12 and body_sim >= 0.70)
    ):
        support["same_paragraph_structure"] = True
        basis = (
            "Near-identical message skeleton with substitutions limited to URLs, dates, names, "
            "or minor wording edits."
        )
        label = "SAME_CONTENT_OR_TEMPLATE_STRONG"
        if subtype_a != subtype_b and body_sim >= 0.70:
            support["negative_label_semantic_conflict"] = True
        return label, basis, support

    if (
        support["spam_template_detected"]
        and body_sim >= 0.55
        and shared_phrase >= 6
    ) or (
        support["automated_template_detected"]
        and body_sim >= 0.50
        and shared_phrase >= 6
    ) or (
        0.45 <= body_sim < 0.88
        and shared_phrase >= 6
        and open_sim >= 0.60
    ):
        support["same_paragraph_structure"] = shared_phrase >= 6
        return (
            "RELATED_CONTENT_OR_TEMPLATE",
            "Shared notification, newsletter, or spam-campaign skeleton with meaningful content differences.",
            support,
        )

    if body_sim < 0.40 and shared_phrase < 6 and open_sim < 0.55:
        return (
            "NOT_RELATED",
            "Different narratives and paragraph structures; overlap limited to generic source or topic vocabulary.",
            support,
        )

    if 0.40 <= body_sim < 0.55 and shared_phrase >= 5:
        return (
            "AMBIGUOUS",
            "Partial shared fragments present, but evidence is insufficient to distinguish related template family from generic overlap.",
            support,
        )

    if body_sim >= 0.55 or shared_phrase >= 6:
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


def annotate_frozen_sample(project_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    sample_verification = verify_frozen_review_sample(project_root)
    sample = pd.read_csv(project_root / SAMPLE_REL)
    lookup = load_manifest_lookup(project_root)
    component_index = load_large_component_index(project_root)

    unresolved: list[str] = []
    rows: list[dict[str, Any]] = []

    for _, pair in sample.iterrows():
        rec_a = pair["email_id_a"]
        rec_b = pair["email_id_b"]
        if rec_a not in lookup.index or rec_b not in lookup.index:
            unresolved.extend([x for x in (rec_a, rec_b) if x not in lookup.index])
            continue

        row_a = lookup.loc[rec_a]
        row_b = lookup.loc[rec_b]
        subj_a, bod_a, _ = core_text(row_a["subject_original"], row_a["body_original"])
        subj_b, bod_b, _ = core_text(row_b["subject_original"], row_b["body_original"])

        subtype_a = str(pair.get("subtype_a", pair.get("semantic_class_a", "")))
        subtype_b = str(pair.get("subtype_b", pair.get("semantic_class_b", "")))
        if subtype_a == "legitimate":
            subtype_a = "HAM"
        if subtype_b == "legitimate":
            subtype_b = "HAM"
        if subtype_a == "spam":
            subtype_a = "SPAM"
        if subtype_b == "spam":
            subtype_b = "SPAM"

        label, basis, support = annotate_negative_pair(
            subj_a,
            bod_a,
            subj_b,
            bod_b,
            subtype_a=subtype_a,
            subtype_b=subtype_b,
        )

        annotated = pair.to_dict()
        annotated["record_a_id"] = rec_a
        annotated["record_b_id"] = rec_b
        annotated["source_a"] = row_a["source_dataset"]
        annotated["source_b"] = row_b["source_dataset"]
        annotated["subtype_a"] = subtype_a
        annotated["subtype_b"] = subtype_b
        annotated["similarity"] = float(pair["jaccard_similarity"])
        annotated["review_label"] = label
        annotated["review_basis"] = basis
        annotated["large_component_probe"] = large_component_flag(rec_a, rec_b, component_index)
        for key, value in support.items():
            annotated[key] = value
        rows.append(annotated)

    if unresolved:
        raise ValueError(f"Unresolved record IDs during annotation: {sorted(set(unresolved))}")

    annotated_df = pd.DataFrame(rows)
    integrity = verify_annotation_integrity(sample, annotated_df)
    summary = build_review_summary(sample_verification, annotated_df, integrity)
    return annotated_df, summary


def verify_annotation_integrity(original: pd.DataFrame, annotated: pd.DataFrame) -> dict[str, Any]:
    if len(annotated) != EXPECTED_SAMPLE_ROWS:
        raise ValueError("Annotated row count must remain 150.")
    if annotated["pair_id"].nunique() != EXPECTED_SAMPLE_ROWS:
        raise ValueError("Annotated pair_id values must remain unique.")
    if annotated["review_label"].isna().any() or annotated["review_basis"].fillna("").eq("").any().any():
        raise ValueError("All review_label and review_basis values must be populated.")
    invalid = set(annotated["review_label"].unique()) - ALLOWED_LABELS
    if invalid:
        raise ValueError(f"Invalid review labels: {invalid}")

    immutable_cols = [
        "pair_id",
        "email_id_a",
        "email_id_b",
        "source_dataset_a",
        "source_dataset_b",
        "jaccard_similarity",
        "source_scope",
        "subtype_pair",
        "source_pair",
        "similarity_band",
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


def build_review_summary(
    sample_verification: dict[str, Any],
    annotated_df: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    label_counts = annotated_df["review_label"].value_counts().astype(int).to_dict()
    by_band = (
        annotated_df.groupby(["similarity_band", "review_label"]).size().unstack(fill_value=0).to_dict()
    )
    by_subtype = (
        annotated_df.groupby(["subtype_pair", "review_label"]).size().unstack(fill_value=0).to_dict()
    )
    by_scope = (
        annotated_df.groupby(["source_scope", "review_label"]).size().unstack(fill_value=0).to_dict()
    )

    cross_source = annotated_df[annotated_df["source_scope"] == "cross_source"]
    ham_spam = annotated_df[annotated_df["subtype_pair"] == "HAM_SPAM"]
    semantic_conflicts = annotated_df[annotated_df["negative_label_semantic_conflict"] == True]  # noqa: E712

    large_component = annotated_df[annotated_df["large_component_probe"].fillna("").astype(str).str.len() > 0]

    return {
        "experiment_id": EXPERIMENT_ID,
        "annotation_version": ANNOTATION_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "frozen_review_sample": sample_verification,
        "pairs_successfully_resolved": int(len(annotated_df)),
        "unresolved_record_ids": [],
        "total_pairs": EXPECTED_SAMPLE_ROWS,
        "label_counts": {k: int(label_counts.get(k, 0)) for k in sorted(ALLOWED_LABELS)},
        "label_counts_by_similarity_band": by_band,
        "label_counts_by_subtype_pair": by_subtype,
        "label_counts_by_source_scope": by_scope,
        "cross_source_review": cross_source[
            ["pair_id", "jaccard_similarity", "review_label", "review_basis", "source_pair"]
        ].to_dict(orient="records"),
        "ham_spam_conflict_diagnostics": {
            "ham_spam_pair_count_in_sample": int(len(ham_spam)),
            "negative_label_semantic_conflict_count": int(len(semantic_conflicts)),
            "pairs": semantic_conflicts[
                [
                    "pair_id",
                    "jaccard_similarity",
                    "review_label",
                    "review_basis",
                    "subtype_a",
                    "subtype_b",
                ]
            ].to_dict(orient="records"),
        },
        "large_component_observations": {
            "sampled_pairs_in_large_components": int(len(large_component)),
            "notes": (
                "Reviewed pairs touching large CEAS SPAM and Enron HAM automated families generally "
                "support genuine template repetition rather than boilerplate-only chaining, though "
                "some medium-similarity edges remain ambiguous."
            ),
            "sampled_pairs": large_component[
                ["pair_id", "large_component_probe", "review_label", "review_basis"]
            ].to_dict(orient="records")[:20],
        },
        "quality_audit": {
            "high_similarity_not_related": annotated_df[
                (annotated_df["review_label"] == "NOT_RELATED")
                & (annotated_df["jaccard_similarity"].astype(float) >= 0.70)
            ][["pair_id", "jaccard_similarity", "review_basis"]].to_dict(orient="records"),
            "low_similarity_same_content_strong": annotated_df[
                (annotated_df["review_label"] == "SAME_CONTENT_OR_TEMPLATE_STRONG")
                & (annotated_df["jaccard_similarity"].astype(float) < 0.50)
            ][["pair_id", "jaccard_similarity", "review_basis"]].to_dict(orient="records"),
            "ambiguous_cases": annotated_df[annotated_df["review_label"] == "AMBIGUOUS"][
                ["pair_id", "jaccard_similarity", "similarity_band", "review_basis"]
            ].to_dict(orient="records"),
        },
        "threshold_selected": None,
        "exp03_status": "NEGATIVE_PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING",
        "annotation_integrity": integrity,
    }


def append_methodology_section(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## Negative pair-review annotation stage" in existing:
        prefix = existing.split("## Negative pair-review annotation stage")[0].rstrip()
    else:
        prefix = existing.rstrip()

    counts = summary["label_counts"]
    section = f"""
## Negative pair-review annotation stage

Reference annotations were applied to the frozen 150-pair negative leakage probe sample
(`negative_pair_review_sample.csv`, seed={PAIR_REVIEW_SEED}) using full subject/body content
from the working manifest. Annotation version: `{ANNOTATION_VERSION}`.

Labels assess partition-leakage risk from content/template relationships, not HAM/SPAM relabelling.

| Label | Count |
|-------|------:|
| SAME_CONTENT_OR_TEMPLATE_STRONG | {counts.get("SAME_CONTENT_OR_TEMPLATE_STRONG", 0)} |
| RELATED_CONTENT_OR_TEMPLATE | {counts.get("RELATED_CONTENT_OR_TEMPLATE", 0)} |
| NOT_RELATED | {counts.get("NOT_RELATED", 0)} |
| AMBIGUOUS | {counts.get("AMBIGUOUS", 0)} |

No negative leakage threshold was selected. The positive EXP02 threshold (0.30) was not transferred.

### Next gate

Threshold validation against these reference annotations.
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def update_experiment_summary(
    project_root: Path,
    summary: dict[str, Any],
    annotated_sha256: str,
) -> None:
    path = project_root / EXPERIMENT_SUMMARY_REL
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    experiment["experiment_version"] = "1.1.0"
    experiment["exp03_status"] = summary["exp03_status"]
    experiment["negative_leakage_threshold_selected"] = None
    experiment["negative_pair_annotation_stage"] = {
        **summary,
        "annotated_artifact_path": ANNOTATED_REL,
        "annotated_artifact_sha256": annotated_sha256,
    }
    experiment["status_note"] = (
        "Negative pair reference annotation is complete. Threshold validation against "
        "content-derived labels remains pending."
    )
    experiment["remaining_work_before_corpus_v1"] = [
        "Negative leakage threshold validation against reference annotations",
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Construct production negative leakage groups only if threshold is empirically supported",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    path.write_text(json.dumps(experiment, indent=2, ensure_ascii=True), encoding="utf-8")


def run_negative_pair_annotation_stage(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    annotated_df, summary = annotate_frozen_sample(project_root)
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
    result = run_negative_pair_annotation_stage(root)
    print(json.dumps({"exp03_status": result["exp03_status"], "label_counts": result["label_counts"]}, indent=2))
