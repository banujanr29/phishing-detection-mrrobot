"""Email Corpus v1 design and read-only composition audit (Notebook 03)."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import select_provisional_positive_population
from email_pipeline.experiments.exp03_negative_leakage import (
    negative_subtype,
    select_provisional_negative_population,
)
from email_pipeline.preprocessing import conservative_normalize, safe_text, sha256_file

CORPUS_DESIGN_VERSION = "corpus_v1_design_v1"
REPORT_DIR_REL = "reports/email_corpus_design"
WORKING_MANIFEST_REL = "datasets/processed/emails/email_record_manifest_v1_working.csv"
EXPECTED_WORKING_MANIFEST_SHA256 = (
    "8427ad3425cf7b9836e61beab32c982f1f1a7af22b901ba971cc66f87d4aff5a"
)
EXPECTED_WORKING_MANIFEST_ROWS = 87786
SEMANTIC_CONFLICTS_REL = "reports/email_preprocessing/negative_label_semantic_conflicts.csv"
LEAKAGE_INTEGRATION_SUMMARY_REL = "reports/email_preprocessing/leakage_policy_integration_summary.json"

NEGATIVE_SOURCES = ["spamassassin", "ceas_08", "enron_csv", "ling"]

CORPUS_V1_DEFINITION = (
    "Email Corpus v1 is the frozen, provenance-preserving set of canonical English records "
    "approved for supervised baseline phishing-vs-non-phishing research after preprocessing, "
    "language validation, artifact handling, duplicate canonicalization, and leakage-group "
    "assignment. Corpus membership defines the defensible eligible research universe; it does "
    "not define train/validation/test partitions, class-balanced training subsets, or model "
    "feature sets."
)

BINARY_POSITIVE_LABEL = "PHISHING"
BINARY_NEGATIVE_LABEL = "NON_PHISHING"

CANDIDATE_PREVIEW_MARKER = "CANDIDATE_PREVIEW_ONLY_NOT_FROZEN"


class CorpusDesignError(Exception):
    """Raised when input invariants fail and Corpus v1 design cannot proceed."""


def load_working_manifest(project_root: Path) -> pd.DataFrame:
    path = project_root / WORKING_MANIFEST_REL
    if not path.exists():
        raise CorpusDesignError(f"Working manifest missing: {path}")
    return pd.read_csv(path, low_memory=False)


def verify_input_state(project_root: Path, manifest: pd.DataFrame) -> dict[str, Any]:
    path = project_root / WORKING_MANIFEST_REL
    file_sha = sha256_file(path)
    row_count = int(len(manifest))
    unique_ids = int(manifest["source_record_id"].nunique())

    result: dict[str, Any] = {
        "path": WORKING_MANIFEST_REL,
        "sha256": file_sha,
        "row_count": row_count,
        "unique_source_record_id": unique_ids,
        "expected_sha256": EXPECTED_WORKING_MANIFEST_SHA256,
        "sha256_matches_expected": file_sha == EXPECTED_WORKING_MANIFEST_SHA256,
        "expected_rows": EXPECTED_WORKING_MANIFEST_ROWS,
    }

    if row_count != EXPECTED_WORKING_MANIFEST_ROWS:
        raise CorpusDesignError(
            f"Working manifest row count mismatch: expected {EXPECTED_WORKING_MANIFEST_ROWS}, got {row_count}"
        )
    if unique_ids != row_count:
        raise CorpusDesignError("Working manifest source_record_id is not unique")

    positives = select_provisional_positive_population(manifest)
    negatives = select_provisional_negative_population(manifest)

    pos_missing_lg = positives[
        positives["leakage_group_id"].fillna("").astype(str).str.strip().eq("")
    ]
    neg_missing_lg = negatives[
        negatives["leakage_group_id"].fillna("").astype(str).str.strip().eq("")
    ]
    if len(pos_missing_lg) > 0 or len(neg_missing_lg) > 0:
        raise CorpusDesignError(
            f"Eligible records missing leakage_group_id: "
            f"positive={len(pos_missing_lg)}, negative={len(neg_missing_lg)}"
        )

    pos_groups = set(positives["leakage_group_id"].astype(str))
    neg_groups = set(negatives["leakage_group_id"].astype(str))
    if pos_groups & neg_groups:
        raise CorpusDesignError("Positive and negative leakage groups share identifiers")

    pos_wrong_class = positives[positives["leakage_group_class"].astype(str) != "POSITIVE"]
    neg_wrong_class = negatives[negatives["leakage_group_class"].astype(str) != "NEGATIVE"]
    if len(pos_wrong_class) > 0 or len(neg_wrong_class) > 0:
        raise CorpusDesignError("Leakage group class mismatch on eligible records")

    review_count = int((manifest["eligibility_status"] == "REVIEW_REQUIRED").sum())
    if review_count > 0:
        raise CorpusDesignError(f"REVIEW_REQUIRED records remain: {review_count}")

    result.update(
        {
            "eligibility_distribution": manifest["eligibility_status"].value_counts().astype(int).to_dict(),
            "source_distribution": manifest["source_dataset"].value_counts().astype(int).to_dict(),
            "positive_eligible_count": int(len(positives)),
            "negative_eligible_count": int(len(negatives)),
            "review_required_count": review_count,
            "leakage_group_completeness": "PASS",
        }
    )
    return result


def assign_training_pool(row: pd.Series) -> str:
    if (
        row["source_dataset"] == "nazario"
        and row["semantic_class"] == "phishing"
        and row["language"] == "en"
        and row["eligibility_status"] == "ELIGIBLE"
        and row["is_canonical"]
    ):
        return "REAL_PHISHING_POOL"
    if (
        row["source_dataset"] == "phishfuzzer_original_seed_v1"
        and row["audit_category"] == "CLEAR_PHISHING"
        and row["language"] == "en"
        and row["eligibility_status"] == "ELIGIBLE"
        and row["is_canonical"]
    ):
        return "SUPPLEMENTARY_PHISHING_POOL"
    if (
        row["source_dataset"] in NEGATIVE_SOURCES
        and row["language"] == "en"
        and row["eligibility_status"] == "ELIGIBLE"
        and row["is_canonical"]
    ):
        subtype = negative_subtype(row["semantic_class"])
        return f"NEGATIVE_{subtype}"
    if row["eligibility_status"] == "HOLDOUT_OOD":
        return "HOLDOUT_OOD"
    if row["eligibility_status"] == "AUXILIARY_ONLY":
        return "AUXILIARY_ONLY"
    if row["eligibility_status"] == "QUARANTINED":
        return "QUARANTINED"
    if row["eligibility_status"] == "EXCLUDED":
        return "EXCLUDED"
    if row["eligibility_status"] == "REVIEW_REQUIRED":
        return "REVIEW_REQUIRED"
    return "OTHER"


def build_corpus_candidates(manifest: pd.DataFrame) -> pd.DataFrame:
    positives = select_provisional_positive_population(manifest)
    negatives = select_provisional_negative_population(manifest)

    pos = positives.copy()
    pos["binary_label"] = BINARY_POSITIVE_LABEL
    pos["negative_subtype"] = ""
    pos["training_pool"] = pos.apply(
        lambda r: "REAL_PHISHING_POOL"
        if r["source_dataset"] == "nazario"
        else "SUPPLEMENTARY_PHISHING_POOL",
        axis=1,
    )

    neg = negatives.copy()
    neg["binary_label"] = BINARY_NEGATIVE_LABEL
    neg["negative_subtype"] = neg["semantic_class"].map(negative_subtype)
    neg["training_pool"] = "NEGATIVE_" + neg["negative_subtype"]

    candidates = pd.concat([pos, neg], ignore_index=True)
    candidates["corpus_candidate_status"] = CANDIDATE_PREVIEW_MARKER
    return candidates.sort_values("source_record_id").reset_index(drop=True)


def positive_candidate_audit(candidates: pd.DataFrame) -> dict[str, Any]:
    pos = candidates[candidates["binary_label"] == BINARY_POSITIVE_LABEL]
    real = pos[pos["training_pool"] == "REAL_PHISHING_POOL"]
    supp = pos[pos["training_pool"] == "SUPPLEMENTARY_PHISHING_POOL"]

    group_sizes = pos.groupby("leakage_group_id")["source_record_id"].transform("count")
    issues: list[str] = []
    if pos["leakage_group_id"].isna().any():
        issues.append("missing_leakage_group_id")
    if (pos["language"] != "en").any():
        issues.append("non_english_language")
    if (pos["eligibility_status"] != "ELIGIBLE").any():
        issues.append("non_eligible_status")
    if (~pos["is_canonical"]).any():
        issues.append("non_canonical")

    lg_counts = Counter(pos["leakage_group_id"].astype(str))
    sizes = list(lg_counts.values())
    return {
        "total_positive_candidates": int(len(pos)),
        "real_phishing_pool": int(len(real)),
        "supplementary_phishing_pool": int(len(supp)),
        "source_distribution": pos["source_dataset"].value_counts().astype(int).to_dict(),
        "language_evidence_distribution": pos["language_evidence_source"]
        .value_counts()
        .astype(int)
        .to_dict(),
        "leakage_group_count": int(len(lg_counts)),
        "singleton_leakage_groups": int(sum(1 for s in sizes if s == 1)),
        "non_singleton_leakage_groups": int(sum(1 for s in sizes if s > 1)),
        "largest_leakage_group": int(max(sizes)) if sizes else 0,
        "records_in_non_singleton_groups": int(sum(s for s in sizes if s > 1)),
        "quality_issue_records": int(
            pos[
                pos["quality_flags"].fillna("").astype(str).str.len() > 2
            ].shape[0]
        ),
        "integrity_issues": issues,
        "blocked": len(issues) > 0,
    }


def negative_candidate_audit(candidates: pd.DataFrame) -> dict[str, Any]:
    neg = candidates[candidates["binary_label"] == BINARY_NEGATIVE_LABEL]
    by_source = neg.groupby("source_dataset").size().astype(int).to_dict()
    by_subtype = neg["negative_subtype"].value_counts().astype(int).to_dict()
    cross = (
        neg.groupby(["source_dataset", "negative_subtype"])
        .size()
        .reset_index(name="count")
        .sort_values(["source_dataset", "negative_subtype"])
    )

    lg_counts = Counter(neg["leakage_group_id"].astype(str))
    sizes = list(lg_counts.values())
    total = len(neg)
    source_pct = {k: round(v / total * 100, 4) for k, v in by_source.items()}

    return {
        "total_negative_candidates": int(total),
        "source_counts": by_source,
        "subtype_counts": by_subtype,
        "source_subtype_counts": cross.to_dict(orient="records"),
        "source_percentage": source_pct,
        "leakage_group_count": int(len(lg_counts)),
        "singleton_leakage_groups": int(sum(1 for s in sizes if s == 1)),
        "non_singleton_leakage_groups": int(sum(1 for s in sizes if s > 1)),
        "largest_leakage_group": int(max(sizes)) if sizes else 0,
        "records_in_non_singleton_groups": int(sum(s for s in sizes if s > 1)),
        "groups_gt_10": int(sum(1 for s in sizes if s > 10)),
        "groups_gt_100": int(sum(1 for s in sizes if s > 100)),
    }


def audit_ham_spam_conflicts(
    project_root: Path,
    manifest: pd.DataFrame,
    candidates: pd.DataFrame,
) -> dict[str, Any]:
    conflict_path = project_root / SEMANTIC_CONFLICTS_REL
    if not conflict_path.exists():
        return {"pair_count": 0, "status": "NO_CONFLICT_FILE", "recommendation": "KEEP_IN_BINARY_CORPUS"}

    conflicts = pd.read_csv(conflict_path)
    record_ids: set[str] = set()
    for col in ("record_a_id", "record_b_id"):
        record_ids.update(conflicts[col].astype(str).tolist())

    rows: list[dict[str, Any]] = []
    lookup = manifest.set_index("source_record_id", drop=False)
    for rid in sorted(record_ids):
        if rid not in lookup.index:
            rows.append({"source_record_id": rid, "status": "RECORD_NOT_IN_MANIFEST"})
            continue
        row = lookup.loc[rid]
        rows.append(
            {
                "source_record_id": rid,
                "source_dataset": row["source_dataset"],
                "semantic_class": row["semantic_class"],
                "negative_subtype": negative_subtype(row["semantic_class"]),
                "binary_label_proposed": BINARY_NEGATIVE_LABEL,
                "eligibility_status": row["eligibility_status"],
                "primary_disposition_reason": row["primary_disposition_reason"],
                "leakage_group_id": row["leakage_group_id"],
                "in_corpus_candidate_set": rid in set(candidates["source_record_id"].astype(str)),
                "exp03_relabel_authorised": False,
                "binary_contradiction": False,
                "assessment": "SUBTYPE_SEMANTIC_INCONSISTENCY_ONLY",
            }
        )

    records_df = pd.DataFrame(rows)
    pairs_in_same_group = []
    for _, pair in conflicts.iterrows():
        a, b = str(pair["record_a_id"]), str(pair["record_b_id"])
        if a in lookup.index and b in lookup.index:
            same = lookup.loc[a, "leakage_group_id"] == lookup.loc[b, "leakage_group_id"]
            pairs_in_same_group.append(
                {
                    "pair_id": pair["pair_id"],
                    "same_leakage_group": bool(same),
                    "jaccard_similarity": float(pair["jaccard_similarity"]),
                }
            )

    all_non_phishing = all(
        r.get("binary_contradiction") is False for r in rows if r.get("status") != "RECORD_NOT_IN_MANIFEST"
    )
    recommendation = (
        "KEEP_IN_BINARY_CORPUS_SUBTYPE_CONFLICT_DIAGNOSTIC_ONLY"
        if all_non_phishing
        else "CORPUS_V1_DECISION_REQUIRED"
    )

    return {
        "pair_count": int(len(conflicts)),
        "unique_affected_records": int(len(record_ids)),
        "affected_records": rows,
        "pair_leakage_group_analysis": pairs_in_same_group,
        "exp03_relabel_authorised": False,
        "binary_phishing_contradiction_detected": not all_non_phishing,
        "recommendation": recommendation,
        "rationale": (
            "EXP03 documented HAM/SPAM near-duplicate pairs as dataset subtype-semantic "
            "inconsistencies, not phishing-vs-non-phishing contradictions. For the binary "
            "Corpus v1 target, both HAM and SPAM map to NON_PHISHING."
        ),
    }


def leakage_group_audit(candidates: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for label, subset in [
        ("POSITIVE", candidates[candidates["binary_label"] == BINARY_POSITIVE_LABEL]),
        ("NEGATIVE", candidates[candidates["binary_label"] == BINARY_NEGATIVE_LABEL]),
    ]:
        grouped = subset.groupby("leakage_group_id").agg(
            group_size=("source_record_id", "count"),
            source_distribution=("source_dataset", lambda s: json.dumps(dict(Counter(s)), sort_keys=True)),
        )
        grouped = grouped.reset_index()
        grouped["leakage_group_class"] = label
        grouped["singleton"] = grouped["group_size"] == 1
        rows.extend(grouped.to_dict(orient="records"))

    return pd.DataFrame(rows).sort_values(["leakage_group_class", "group_size"], ascending=[True, False])


def source_shortcut_audit(candidates: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    pos = candidates[candidates["binary_label"] == BINARY_POSITIVE_LABEL]
    neg = candidates[candidates["binary_label"] == BINARY_NEGATIVE_LABEL]

    pos_by_source = pos["source_dataset"].value_counts()
    neg_by_source = neg["source_dataset"].value_counts()
    all_sources = sorted(set(manifest["source_dataset"].astype(str).unique()))

    rows: list[dict[str, Any]] = []
    for source in all_sources:
        p = int(pos_by_source.get(source, 0))
        n = int(neg_by_source.get(source, 0))
        total = p + n
        rows.append(
            {
                "source": source,
                "positive_count": p,
                "negative_count": n,
                "total_in_corpus_candidates": total,
                "positive_fraction_of_source_candidates": round(p / total, 6) if total else 0.0,
                "negative_fraction_of_source_candidates": round(n / total, 6) if total else 0.0,
                "positive_fraction_of_all_positives": round(p / len(pos), 6) if len(pos) else 0.0,
                "negative_fraction_of_all_negatives": round(n / len(neg), 6) if len(neg) else 0.0,
                "source_shortcut_risk": (
                    "HIGH" if (p > 0 and n == 0) or (n > 0 and p == 0) else "MIXED_OR_NONE"
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("total_in_corpus_candidates", ascending=False)


def text_quality_audit(candidates: pd.DataFrame) -> dict[str, Any]:
    def norm_len(text: object) -> int:
        return len(conservative_normalize(safe_text(text)))

    subj_missing = candidates["subject_original"].fillna("").astype(str).str.strip().eq("")
    bod_missing = candidates["body_original"].fillna("").astype(str).str.strip().eq("")
    subj_empty_norm = candidates["subject_original"].map(lambda t: norm_len(t) == 0)
    bod_empty_norm = candidates["body_original"].map(lambda t: norm_len(t) == 0)
    bod_len = candidates["body_original"].map(lambda t: norm_len(t))
    both_empty = subj_empty_norm & bod_empty_norm
    very_short = bod_len.lt(40) & bod_len.gt(0)
    very_long = bod_len.gt(20000)

    def by_source(mask: pd.Series) -> dict[str, int]:
        return (
            candidates.loc[mask, "source_dataset"].value_counts().astype(int).to_dict()
            if mask.any()
            else {}
        )

    return {
        "missing_subject": int(subj_missing.sum()),
        "missing_body": int(bod_missing.sum()),
        "empty_subject_after_normalization": int(subj_empty_norm.sum()),
        "empty_body_after_normalization": int(bod_empty_norm.sum()),
        "both_empty_after_normalization": int(both_empty.sum()),
        "very_short_body_1_39_chars": int(very_short.sum()),
        "very_long_body_gt_20000_chars": int(very_long.sum()),
        "by_source_missing_body": by_source(bod_missing),
        "by_source_both_empty": by_source(both_empty),
        "note": (
            "Counts are descriptive corpus-quality evidence only. No automatic exclusion "
            "applied beyond existing Notebook 02 eligibility decisions."
        ),
    }


def duplicate_reconciliation_audit(manifest: pd.DataFrame, candidates: pd.DataFrame) -> dict[str, Any]:
    non_canonical_in_candidates = int((~candidates["is_canonical"]).sum())
    dup_ids = candidates["source_record_id"].duplicated().sum()
    multi_group = (
        candidates.groupby("source_record_id")["leakage_group_id"].nunique().gt(1).sum()
    )

    excluded_non_canonical = manifest[~manifest["is_canonical"]]
    return {
        "candidate_count": int(len(candidates)),
        "all_candidates_canonical": non_canonical_in_candidates == 0,
        "non_canonical_in_candidates": non_canonical_in_candidates,
        "duplicate_source_record_id_in_candidates": int(dup_ids),
        "records_in_multiple_leakage_groups": int(multi_group),
        "excluded_non_canonical_manifest_rows": int(len(excluded_non_canonical)),
        "status": "PASS"
        if non_canonical_in_candidates == 0 and dup_ids == 0 and multi_group == 0
        else "FAIL",
    }


def holdout_auxiliary_audit(manifest: pd.DataFrame) -> dict[str, Any]:
    holdout = manifest[manifest["eligibility_status"] == "HOLDOUT_OOD"]
    auxiliary = manifest[manifest["eligibility_status"] == "AUXILIARY_ONLY"]

    return {
        "holdout_ood_count": int(len(holdout)),
        "holdout_by_source": holdout["source_dataset"].value_counts().astype(int).to_dict(),
        "holdout_intended_role": "Out-of-distribution / robustness evaluation (not baseline Corpus v1)",
        "auxiliary_only_count": int(len(auxiliary)),
        "auxiliary_by_source": auxiliary["source_dataset"].value_counts().astype(int).to_dict(),
        "auxiliary_intended_role": "Supporting validation/audit (not baseline Corpus v1 training universe)",
        "any_holdout_in_candidate_definition": False,
        "any_auxiliary_in_candidate_definition": False,
    }


def corpus_accounting(manifest: pd.DataFrame, candidates: pd.DataFrame) -> dict[str, Any]:
    total = int(len(manifest))
    candidate_ids = set(candidates["source_record_id"].astype(str))

    primary = manifest["eligibility_status"].value_counts().astype(int).to_dict()
    excluded = int((manifest["eligibility_status"] == "EXCLUDED").sum())
    holdout = int((manifest["eligibility_status"] == "HOLDOUT_OOD").sum())
    auxiliary = int((manifest["eligibility_status"] == "AUXILIARY_ONLY").sum())
    quarantined = int((manifest["eligibility_status"] == "QUARANTINED").sum())
    eligible = int((manifest["eligibility_status"] == "ELIGIBLE").sum())

    eligible_non_canonical = manifest[
        (manifest["eligibility_status"] == "ELIGIBLE") & (~manifest["is_canonical"])
    ]
    eligible_canonical = int(eligible - len(eligible_non_canonical))

    return {
        "raw_total": total,
        "corpus_v1_candidate_total": int(len(candidates)),
        "positive_candidates": int((candidates["binary_label"] == BINARY_POSITIVE_LABEL).sum()),
        "negative_candidates": int((candidates["binary_label"] == BINARY_NEGATIVE_LABEL).sum()),
        "primary_eligibility_status_counts": primary,
        "eligible_manifest_rows": eligible,
        "eligible_canonical_rows": eligible_canonical,
        "eligible_non_canonical_rows": int(len(eligible_non_canonical)),
        "eligible_non_canonical_examples": eligible_non_canonical[
            ["source_record_id", "canonical_of_email_id", "source_dataset"]
        ].head(10).to_dict(orient="records"),
        "excluded_total": excluded,
        "holdout_total": holdout,
        "auxiliary_total": auxiliary,
        "quarantined_total": quarantined,
        "accounting_equation": (
            "candidates + excluded + holdout + auxiliary + quarantined + eligible_non_canonical = raw_total"
        ),
        "accounting_sum": int(len(candidates))
        + excluded
        + holdout
        + auxiliary
        + quarantined
        + int(len(eligible_non_canonical)),
        "accounting_residual": total
        - (
            int(len(candidates))
            + excluded
            + holdout
            + auxiliary
            + quarantined
            + int(len(eligible_non_canonical))
        ),
    }


def build_component_decision_table(manifest: pd.DataFrame) -> pd.DataFrame:
    canonical = manifest[manifest["is_canonical"]]
    rows: list[dict[str, Any]] = []

    def add(
        component: str,
        mask: pd.Series,
        proposed_role: str,
        reason: str,
        status: str,
        current_role: str = "",
    ) -> None:
        subset = canonical[mask]
        rows.append(
            {
                "component": component,
                "current_count": int(len(subset)),
                "current_role": current_role or component,
                "current_eligibility": (
                    subset["eligibility_status"].value_counts().to_dict() if len(subset) else {}
                ),
                "proposed_corpus_v1_role": proposed_role,
                "reason": reason,
                "decision_status": status,
            }
        )

    add(
        "Nazario REAL phishing",
        (canonical["source_dataset"] == "nazario")
        & (canonical["semantic_class"] == "phishing")
        & (canonical["language"] == "en")
        & (canonical["eligibility_status"] == "ELIGIBLE"),
        "Corpus v1 PHISHING (REAL_PHISHING_POOL)",
        "Notebook 02 eligible English Nazario phishing with leakage group assigned",
        "INCLUDE_POSITIVE",
    )
    add(
        "PhishFuzzer CLEAR phishing",
        (canonical["source_dataset"] == "phishfuzzer_original_seed_v1")
        & (canonical["audit_category"] == "CLEAR_PHISHING")
        & (canonical["language"] == "en")
        & (canonical["eligibility_status"] == "ELIGIBLE"),
        "Corpus v1 PHISHING (SUPPLEMENTARY_PHISHING_POOL)",
        "PhishFuzzer audit CLEAR_PHISHING, English, eligible, canonical",
        "INCLUDE_POSITIVE",
    )
    for source in NEGATIVE_SOURCES:
        for subtype, sem in [("HAM", "legitimate"), ("SPAM", "spam")]:
            add(
                f"{source} {subtype}",
                (canonical["source_dataset"] == source)
                & (canonical["semantic_class"] == sem)
                & (canonical["language"] == "en")
                & (canonical["eligibility_status"] == "ELIGIBLE"),
                f"Corpus v1 NON_PHISHING ({subtype})",
                f"Notebook 02 eligible English {subtype} from approved negative source",
                "INCLUDE_NEGATIVE",
            )
    add(
        "Nigerian Fraud",
        canonical["source_dataset"] == "nigerian_fraud",
        "Holdout OOD evaluation",
        "Notebook 02 HOLDOUT_OOD policy for Nigerian Fraud",
        "HOLDOUT",
        "HOLDOUT_OOD",
    )
    add(
        "Phishing Validation",
        canonical["source_dataset"] == "phishing_validation_emails",
        "Auxiliary validation",
        "Notebook 02 AUXILIARY_ONLY policy",
        "AUXILIARY",
        "AUXILIARY_ONLY",
    )
    add(
        "PhishFuzzer LIKELY phishing",
        (canonical["audit_category"] == "LIKELY_PHISHING")
        | (canonical["primary_disposition_reason"] == "LIKELY_PHISHING"),
        "Outside baseline Corpus v1",
        "Quarantined/likely phishing not promoted to Corpus v1 without further review",
        "QUARANTINE",
    )
    add(
        "PhishFuzzer scam/fraud excluded",
        (canonical["primary_disposition_reason"] == "GENERIC_SCAM_FRAUD_EXCLUDED")
        | (canonical["audit_category"] == "GENERIC_SCAM_FRAUD"),
        "Excluded from Corpus v1",
        "PhishFuzzer audit excluded generic scam/fraud from phishing-positive pool",
        "EXCLUDE",
    )
    add(
        "PhishFuzzer generic spam excluded",
        (canonical["primary_disposition_reason"] == "GENERIC_SPAM_EXCLUDED")
        | (canonical["audit_category"] == "GENERIC_SPAM"),
        "Excluded from Corpus v1",
        "Generic spam excluded from supplementary phishing pool",
        "EXCLUDE",
    )
    add(
        "PhishFuzzer non-English",
        (canonical["source_dataset"] == "phishfuzzer_original_seed_v1")
        & (canonical["language"] != "en")
        & (canonical["eligibility_status"] == "EXCLUDED"),
        "Excluded from Corpus v1",
        "Non-English PhishFuzzer records excluded by language policy",
        "EXCLUDE",
    )
    add(
        "Nazario non-English/unresolved",
        (canonical["source_dataset"] == "nazario")
        & (
            canonical["primary_disposition_reason"].isin(
                ["CONFIRMED_NON_ENGLISH", "LANGUAGE_UNRESOLVED"]
            )
            | (canonical["language"] != "en")
        )
        & (canonical["eligibility_status"] == "EXCLUDED"),
        "Excluded from Corpus v1",
        "EXP01 / Notebook 02 language policy exclusions",
        "EXCLUDE",
    )
    add(
        "Enron spam blocked",
        (canonical["source_dataset"] == "enron_csv")
        & (canonical["semantic_class"] == "spam")
        & (canonical["eligibility_status"] == "EXCLUDED"),
        "Excluded from Corpus v1",
        "Enron spam not approved as eligible negative hard-negative pool member",
        "EXCLUDE",
    )
    add(
        "System artifacts",
        canonical["primary_disposition_reason"] == "SYSTEM_ARTIFACT",
        "Excluded from Corpus v1",
        "Mailbox/system artifact exclusion (e.g. nazario:000069)",
        "EXCLUDE",
    )

    return pd.DataFrame(rows)


def build_exclusion_audit(manifest: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    non_candidates = manifest[
        ~manifest["source_record_id"].isin(set(candidates["source_record_id"].astype(str)))
    ]
    grouped = (
        non_candidates.groupby(["eligibility_status", "primary_disposition_reason", "source_dataset"])
        .size()
        .reset_index(name="count")
        .sort_values(["eligibility_status", "count"], ascending=[True, False])
    )
    return grouped


def proposed_corpus_schema() -> dict[str, Any]:
    return {
        "model_input_fields": ["subject", "body"],
        "target_fields": ["binary_label"],
        "subtype_metadata_fields": ["negative_subtype"],
        "provenance_control_fields": [
            "source_record_id",
            "source",
            "training_pool",
            "language",
            "language_evidence_source",
            "language_confidence",
            "is_canonical",
            "canonical_of_email_id",
            "leakage_group_id",
            "leakage_group_class",
            "leakage_group_size",
            "leakage_policy_version",
            "eligibility_status",
            "primary_disposition_reason",
            "quality_flags",
            "audit_category",
            "audit_reason",
            "provenance_type",
            "collection_context",
            "source_lineage",
            "semantic_class",
            "source_original_label",
        ],
        "future_feature_exclusion_recommendation": [
            "source",
            "source_record_id",
            "training_pool",
            "language_evidence_source",
            "leakage_group_id",
            "eligibility_status",
            "primary_disposition_reason",
            "audit_category",
            "raw dataset label fields used only for provenance",
        ],
        "note": "Schema design only; no frozen Corpus v1 manifest created in this task.",
    }


def corpus_versioning_freeze_policy() -> dict[str, Any]:
    return {
        "immutability": "Frozen Corpus v1 manifests must be immutable once published.",
        "version_increment": "Any later membership or policy change requires Corpus v1.1 or Corpus v2.",
        "required_freeze_metadata": [
            "corpus_version",
            "creation_timestamp_utc",
            "source_working_manifest_sha256",
            "row_count",
            "binary_label_counts",
            "source_counts",
            "pool_counts",
            "leakage_policy_version",
            "exp01_nazario_language_manifest_sha256",
            "exp02_positive_leakage_policy_hash",
            "exp03_negative_leakage_policy_hash",
            "corpus_manifest_sha256",
            "code_git_commit_if_available",
        ],
        "not_included_at_freeze": [
            "train_validation_test_assignments",
            "class_balanced_subsets",
            "model_features",
        ],
    }


def future_split_requirements() -> dict[str, Any]:
    return {
        "partition_unit": "leakage_group_id (atomic; never split members across partitions)",
        "determinism": "Fixed random seed recorded at split freeze",
        "test_set_policy": "Final test untouched after creation",
        "validation_role": "Tuning and experimental decisions only on validation",
        "constraints_to_consider": [
            "class_distribution",
            "source_distribution",
            "positive_pool_distribution (REAL vs SUPPLEMENTARY)",
            "negative_subtype_distribution (HAM vs SPAM)",
        ],
        "train_validation_test_percentages": "TO_BE_SELECTED_IN_SPLIT_DESIGN",
        "explicit_non_defaults": "No default 80/10/10 split without evidence-based justification",
        "notebook_owner": "Notebook 04 (future task)",
    }


def assess_readiness(
    input_verification: dict[str, Any],
    positive_audit: dict[str, Any],
    ham_spam: dict[str, Any],
    duplicate_audit: dict[str, Any],
    accounting: dict[str, Any],
) -> tuple[str, list[str]]:
    blockers: list[str] = []

    if not input_verification.get("sha256_matches_expected"):
        blockers.append("Working manifest SHA-256 differs from documented post-integration hash")
    if positive_audit.get("blocked"):
        blockers.append(f"Positive candidate integrity issues: {positive_audit.get('integrity_issues')}")
    if ham_spam.get("recommendation") == "CORPUS_V1_DECISION_REQUIRED":
        blockers.append("HAM/SPAM semantic conflicts may create binary-label contradictions")
    if duplicate_audit.get("status") != "PASS":
        blockers.append("Duplicate/canonical reconciliation failed")
    if accounting.get("accounting_residual", 0) != 0:
        blockers.append(
            f"Corpus accounting residual non-zero: {accounting.get('accounting_residual')}"
        )

    if blockers:
        return "CORPUS_V1_DESIGN_BLOCKED", blockers
    return "CORPUS_V1_DESIGN_READY_FOR_REVIEW", []


def write_methodology(
    project_root: Path,
    summary: dict[str, Any],
) -> None:
    acc = summary["corpus_accounting"]
    pos = summary["positive_audit"]
    neg = summary["negative_audit"]
    ham = summary["ham_spam_conflict_audit"]
    content = f"""# Email Corpus v1 — Design Methodology

**Design version:** `{CORPUS_DESIGN_VERSION}`  
**Status:** Read-only composition audit — **Corpus v1 NOT frozen**

## Definition of Email Corpus v1

{CORPUS_V1_DEFINITION}

## Corpus membership vs training subset

| Concept | Meaning |
|---------|---------|
| **Corpus v1 membership** | Defensible eligible research universe after Notebook 02 preprocessing |
| **Training subset / class-ratio policy** | Decided in later experiments (positive sufficiency, negative/class-ratio baseline) |

Corpus v1 is **not** a balanced training set, SMOTE dataset, or train/validation/test split.

## Binary target semantics

| binary_label | Source |
|--------------|--------|
| `{BINARY_POSITIVE_LABEL}` | REAL_PHISHING_POOL + SUPPLEMENTARY_PHISHING_POOL |
| `{BINARY_NEGATIVE_LABEL}` | Eligible English negatives from approved sources (HAM and SPAM both NON_PHISHING) |

## Input working manifest

| Field | Value |
|-------|------:|
| Path | `{WORKING_MANIFEST_REL}` |
| SHA-256 | `{summary['input_verification']['sha256']}` |
| Rows | {summary['input_verification']['row_count']} |

## Candidate composition (natural, not balanced)

| Class | Count |
|-------|------:|
| Positive (PHISHING) | {acc['positive_candidates']} |
| Negative (NON_PHISHING) | {acc['negative_candidates']} |
| **Total candidates** | **{acc['corpus_v1_candidate_total']}** |
| Natural P:N ratio | 1 : {summary['natural_pn_ratio']:.2f} |

### Positive breakdown

- REAL_PHISHING_POOL: {pos['real_phishing_pool']}
- SUPPLEMENTARY_PHISHING_POOL: {pos['supplementary_phishing_pool']}

### Negative breakdown

- HAM: {neg['subtype_counts'].get('HAM', 0)}
- SPAM: {neg['subtype_counts'].get('SPAM', 0)}

## HAM/SPAM semantic-conflict assessment

- Conflict pairs documented: {ham['pair_count']}
- Unique affected records: {ham['unique_affected_records']}
- EXP03 relabelling authorised: **No**
- Recommendation: **{ham['recommendation']}**

## Leakage-group partition rule (future Notebook 04)

All members of a `leakage_group_id` must remain in the **same** train/validation/test partition.

## Readiness

**{summary['readiness_status']}**

{chr(10).join('- ' + b for b in summary.get('readiness_blockers', [])) or '- No blockers identified'}

## Explicit exclusions from this task

- No Corpus v1 freeze
- No train/validation/test splits
- No undersampling, oversampling, or SMOTE
- No feature engineering or model training
"""
    (project_root / REPORT_DIR_REL / "corpus_v1_design_methodology.md").write_text(
        content, encoding="utf-8"
    )


def run_corpus_v1_design(project_root: Path, *, write_outputs: bool = True) -> dict[str, Any]:
    manifest = load_working_manifest(project_root)
    input_verification = verify_input_state(project_root, manifest)
    candidates = build_corpus_candidates(manifest)

    positive_audit = positive_candidate_audit(candidates)
    negative_audit = negative_candidate_audit(candidates)
    ham_spam = audit_ham_spam_conflicts(project_root, manifest, candidates)
    leakage_df = leakage_group_audit(candidates)
    source_df = source_shortcut_audit(candidates, manifest)
    text_quality = text_quality_audit(candidates)
    duplicate_audit = duplicate_reconciliation_audit(manifest, candidates)
    holdout_audit = holdout_auxiliary_audit(manifest)
    accounting = corpus_accounting(manifest, candidates)
    component_table = build_component_decision_table(manifest)
    exclusion_df = build_exclusion_audit(manifest, candidates)
    schema = proposed_corpus_schema()
    freeze_policy = corpus_versioning_freeze_policy()
    split_requirements = future_split_requirements()

    pn_ratio = accounting["negative_candidates"] / accounting["positive_candidates"]

    readiness_status, readiness_blockers = assess_readiness(
        input_verification,
        positive_audit,
        ham_spam,
        duplicate_audit,
        accounting,
    )

    candidate_composition = pd.DataFrame(
        [
            {
                "binary_label": BINARY_POSITIVE_LABEL,
                "training_pool": "REAL_PHISHING_POOL",
                "count": positive_audit["real_phishing_pool"],
            },
            {
                "binary_label": BINARY_POSITIVE_LABEL,
                "training_pool": "SUPPLEMENTARY_PHISHING_POOL",
                "count": positive_audit["supplementary_phishing_pool"],
            },
            {
                "binary_label": BINARY_NEGATIVE_LABEL,
                "training_pool": "HAM",
                "count": negative_audit["subtype_counts"].get("HAM", 0),
            },
            {
                "binary_label": BINARY_NEGATIVE_LABEL,
                "training_pool": "SPAM",
                "count": negative_audit["subtype_counts"].get("SPAM", 0),
            },
        ]
    )

    summary: dict[str, Any] = {
        "corpus_design_version": CORPUS_DESIGN_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_v1_frozen": False,
        "candidate_preview_marker": CANDIDATE_PREVIEW_MARKER,
        "corpus_v1_definition": CORPUS_V1_DEFINITION,
        "input_verification": input_verification,
        "positive_audit": positive_audit,
        "negative_audit": negative_audit,
        "ham_spam_conflict_audit": ham_spam,
        "text_quality_audit": text_quality,
        "duplicate_reconciliation": duplicate_audit,
        "holdout_auxiliary_audit": holdout_audit,
        "corpus_accounting": accounting,
        "natural_pn_ratio": round(float(pn_ratio), 4),
        "proposed_schema": schema,
        "corpus_versioning_freeze_policy": freeze_policy,
        "future_split_requirements": split_requirements,
        "readiness_status": readiness_status,
        "readiness_blockers": readiness_blockers,
        "source_shortcut_high_risk_sources": source_df[
            source_df["source_shortcut_risk"] == "HIGH"
        ]["source"].tolist(),
    }

    if write_outputs:
        report_dir = project_root / REPORT_DIR_REL
        report_dir.mkdir(parents=True, exist_ok=True)

        write_methodology(project_root, summary)

        candidate_composition.to_csv(report_dir / "corpus_v1_candidate_composition.csv", index=False)
        source_df.to_csv(report_dir / "corpus_v1_source_composition.csv", index=False)
        leakage_df.to_csv(report_dir / "corpus_v1_leakage_group_composition.csv", index=False)
        exclusion_df.to_csv(report_dir / "corpus_v1_exclusion_audit.csv", index=False)
        component_table.to_csv(report_dir / "corpus_v1_component_decisions.csv", index=False)

        preview_cols = [
            "source_record_id",
            "source_dataset",
            "binary_label",
            "negative_subtype",
            "training_pool",
            "language",
            "language_evidence_source",
            "is_canonical",
            "leakage_group_id",
            "leakage_group_class",
            "leakage_group_size",
            "leakage_policy_version",
            "eligibility_status",
            "primary_disposition_reason",
            "corpus_candidate_status",
        ]
        preview = candidates[preview_cols].copy()
        preview.to_csv(report_dir / "email_corpus_v1_candidate_preview.csv", index=False)

        ham_records = pd.DataFrame(ham_spam.get("affected_records", []))
        if not ham_records.empty:
            ham_records.to_csv(report_dir / "corpus_v1_ham_spam_conflict_records.csv", index=False)

        with (report_dir / "corpus_v1_design_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=True, default=str)

        summary["artifact_paths"] = {
            "methodology": f"{REPORT_DIR_REL}/corpus_v1_design_methodology.md",
            "candidate_preview": f"{REPORT_DIR_REL}/email_corpus_v1_candidate_preview.csv",
            "design_summary": f"{REPORT_DIR_REL}/corpus_v1_design_summary.json",
        }

    return summary
