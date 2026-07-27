"""Controlled freeze of Email Corpus v1 from approved Notebook 03 membership."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.corpus_design import (
    BINARY_NEGATIVE_LABEL,
    BINARY_POSITIVE_LABEL,
    CORPUS_DESIGN_VERSION,
    build_corpus_candidates,
    load_working_manifest,
    verify_input_state,
)
from email_pipeline.preprocessing import (
    EXP01_POLICY_VERSION,
    NAZARIO_LANGUAGE_MANIFEST_REL,
    NAZARIO_LANGUAGE_MANIFEST_SHA256,
    sha256_file,
)

CORPUS_VERSION = "email_corpus_v1"
CORPUS_NAME = "Email Corpus v1"
FREEZE_STATUS = "FROZEN"
CORPUS_REL = "datasets/processed/emails/email_corpus_v1.csv"
CORPUS_MANIFEST_REL = "datasets/processed/emails/email_corpus_v1_manifest.json"
REPORT_DIR_REL = "reports/email_corpus_design"

DESIGN_SUMMARY_REL = f"{REPORT_DIR_REL}/corpus_v1_design_summary.json"
CANDIDATE_PREVIEW_REL = f"{REPORT_DIR_REL}/email_corpus_v1_candidate_preview.csv"
FREEZE_REPORT_REL = f"{REPORT_DIR_REL}/corpus_v1_freeze_report.md"
FREEZE_SUMMARY_REL = f"{REPORT_DIR_REL}/corpus_v1_freeze_summary.json"

LEAKAGE_INTEGRATION_SUMMARY_REL = "reports/email_preprocessing/leakage_policy_integration_summary.json"
EXP02_FINAL_ASSESSMENT_REL = (
    "reports/email_preprocessing/experiments/exp02_campaign_grouping/final_threshold_assessment.json"
)
EXP02_RECALL_SUMMARY_REL = (
    "reports/email_preprocessing/experiments/exp02_campaign_grouping/candidate_generation_recall_summary.json"
)
EXP03_FINAL_ASSESSMENT_REL = (
    "reports/email_preprocessing/experiments/exp03_negative_leakage/final_negative_threshold_assessment.json"
)
EXP03_RECALL_SUMMARY_REL = (
    "reports/email_preprocessing/experiments/exp03_negative_leakage/negative_candidate_recall_summary.json"
)
HAM_SPAM_CONFLICTS_REL = "reports/email_corpus_design/corpus_v1_ham_spam_conflict_records.csv"

EXPECTED_POSITIVE = 1493
EXPECTED_NEGATIVE = 63099
EXPECTED_TOTAL = 64592
EXPECTED_POS_GROUPS = 1144
EXPECTED_NEG_GROUPS = 51555
EXPECTED_LARGEST_POS_GROUP = 26
EXPECTED_LARGEST_NEG_GROUP = 237

CORPUS_OUTPUT_COLUMNS = [
    "source_record_id",
    "source_dataset",
    "subject_original",
    "body_original",
    "binary_label",
    "negative_subtype",
    "positive_pool",
    "language",
    "language_evidence_source",
    "language_confidence",
    "eligibility_status",
    "leakage_group_id",
    "leakage_group_class",
    "leakage_group_size",
    "leakage_policy_version",
    "is_canonical",
    "semantic_class",
    "audit_category",
    "primary_disposition_reason",
    "ham_spam_subtype_conflict_diagnostic",
    "corpus_version",
    "corpus_freeze_status",
]

FIELD_ROLES: dict[str, str] = {
    "subject_original": "MODEL_INPUT",
    "body_original": "MODEL_INPUT",
    "binary_label": "TARGET",
    "negative_subtype": "DIAGNOSTIC_ONLY",
    "positive_pool": "PROVENANCE_ONLY",
    "source_record_id": "PROVENANCE_ONLY",
    "source_dataset": "PROVENANCE_ONLY",
    "language": "PROVENANCE_ONLY",
    "language_evidence_source": "PROVENANCE_ONLY",
    "language_confidence": "PROVENANCE_ONLY",
    "eligibility_status": "PROVENANCE_ONLY",
    "leakage_group_id": "SPLIT_CONTROL",
    "leakage_group_class": "SPLIT_CONTROL",
    "leakage_group_size": "SPLIT_CONTROL",
    "leakage_policy_version": "SPLIT_CONTROL",
    "is_canonical": "PROVENANCE_ONLY",
    "semantic_class": "PROVENANCE_ONLY",
    "audit_category": "PROVENANCE_ONLY",
    "primary_disposition_reason": "PROVENANCE_ONLY",
    "ham_spam_subtype_conflict_diagnostic": "DIAGNOSTIC_ONLY",
    "corpus_version": "PROVENANCE_ONLY",
    "corpus_freeze_status": "PROVENANCE_ONLY",
}


class CorpusFreezeError(Exception):
    """Raised when Corpus v1 freeze invariants fail."""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise CorpusFreezeError(f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_notebook03_design(project_root: Path) -> dict[str, Any]:
    summary_path = project_root / DESIGN_SUMMARY_REL
    preview_path = project_root / CANDIDATE_PREVIEW_REL
    design = _load_json(summary_path)

    readiness = design.get("readiness_status")
    if readiness != "CORPUS_V1_DESIGN_READY_FOR_REVIEW":
        raise CorpusFreezeError(
            f"Notebook 03 readiness is not approved for freeze: {readiness}"
        )
    if design.get("corpus_v1_frozen"):
        raise CorpusFreezeError("Design summary indicates corpus already frozen")

    if not preview_path.exists():
        raise CorpusFreezeError(f"Candidate preview missing: {preview_path}")

    preview = pd.read_csv(preview_path)
    preview_ids = set(preview["source_record_id"].astype(str))
    expected_total = int(design["corpus_accounting"]["corpus_v1_candidate_total"])

    return {
        "readiness_status": readiness,
        "corpus_design_version": design.get("corpus_design_version"),
        "design_summary_sha256": sha256_file(summary_path),
        "candidate_preview_sha256": sha256_file(preview_path),
        "candidate_preview_count": int(len(preview)),
        "candidate_preview_ids": preview_ids,
        "expected_positive": int(design["positive_audit"]["total_positive_candidates"]),
        "expected_negative": int(design["negative_audit"]["total_negative_candidates"]),
        "expected_total": expected_total,
    }


def build_frozen_corpus_frame(
    manifest: pd.DataFrame,
    *,
    conflict_record_ids: set[str] | None = None,
) -> pd.DataFrame:
    candidates = build_corpus_candidates(manifest)
    conflict_record_ids = conflict_record_ids or set()

    rows = candidates.copy()
    rows["positive_pool"] = rows.apply(
        lambda r: r["training_pool"]
        if r["binary_label"] == BINARY_POSITIVE_LABEL
        else "",
        axis=1,
    )
    rows["ham_spam_subtype_conflict_diagnostic"] = rows["source_record_id"].astype(str).isin(
        conflict_record_ids
    )
    rows["corpus_version"] = CORPUS_VERSION
    rows["corpus_freeze_status"] = FREEZE_STATUS

    corpus = rows[CORPUS_OUTPUT_COLUMNS].copy()
    corpus = corpus.sort_values("source_record_id").reset_index(drop=True)
    return corpus


def load_conflict_record_ids(project_root: Path) -> set[str]:
    path = project_root / HAM_SPAM_CONFLICTS_REL
    if path.exists():
        conflicts = pd.read_csv(path)
        return set(conflicts["source_record_id"].astype(str))

    alt = project_root / "reports/email_preprocessing/negative_label_semantic_conflicts.csv"
    if not alt.exists():
        return set()

    conflicts = pd.read_csv(alt)
    ids: set[str] = set()
    for col in ("record_a_id", "record_b_id"):
        if col in conflicts.columns:
            ids.update(conflicts[col].astype(str).tolist())
    return ids


def assert_freeze_invariants(
    corpus: pd.DataFrame,
    manifest: pd.DataFrame,
    design_verification: dict[str, Any],
    preview_ids: set[str],
) -> dict[str, Any]:
    errors: list[str] = []
    n = len(corpus)

    if n != EXPECTED_TOTAL:
        errors.append(f"record_count {n} != {EXPECTED_TOTAL}")
    pos = int((corpus["binary_label"] == BINARY_POSITIVE_LABEL).sum())
    neg = int((corpus["binary_label"] == BINARY_NEGATIVE_LABEL).sum())
    if pos != EXPECTED_POSITIVE:
        errors.append(f"positive_count {pos} != {EXPECTED_POSITIVE}")
    if neg != EXPECTED_NEGATIVE:
        errors.append(f"negative_count {neg} != {EXPECTED_NEGATIVE}")

    if corpus["source_record_id"].nunique() != n:
        errors.append("source_record_id not unique in frozen corpus")

    if corpus["leakage_group_id"].isna().any() or (
        corpus["leakage_group_id"].astype(str).str.strip() == ""
    ).any():
        errors.append("missing leakage_group_id in frozen corpus")

    corpus_ids = set(corpus["source_record_id"].astype(str))
    if corpus_ids != preview_ids:
        missing = preview_ids - corpus_ids
        extra = corpus_ids - preview_ids
        if missing:
            errors.append(f"candidate records lost: {len(missing)}")
        if extra:
            errors.append(f"unexpected records added: {len(extra)}")

    for status in ("HOLDOUT_OOD", "AUXILIARY_ONLY", "REVIEW_REQUIRED", "EXCLUDED", "QUARANTINED"):
        bad = corpus[corpus["eligibility_status"] == status]
        if len(bad) > 0:
            errors.append(f"forbidden eligibility_status {status}: {len(bad)} rows")

    if (~corpus["is_canonical"]).any():
        errors.append("non-canonical record in frozen corpus")

    group_labels = corpus.groupby("leakage_group_id")["binary_label"].nunique()
    mixed = group_labels[group_labels > 1]
    if len(mixed) > 0:
        errors.append(f"mixed-class leakage groups: {len(mixed)}")

    holdout_in_manifest = int((manifest["eligibility_status"] == "HOLDOUT_OOD").sum())
    aux_in_manifest = int((manifest["eligibility_status"] == "AUXILIARY_ONLY").sum())

    pos_groups = corpus[corpus["binary_label"] == BINARY_POSITIVE_LABEL]["leakage_group_id"].nunique()
    neg_groups = corpus[corpus["binary_label"] == BINARY_NEGATIVE_LABEL]["leakage_group_id"].nunique()
    pos_largest = int(
        corpus[corpus["binary_label"] == BINARY_POSITIVE_LABEL]
        .groupby("leakage_group_id")
        .size()
        .max()
    )
    neg_largest = int(
        corpus[corpus["binary_label"] == BINARY_NEGATIVE_LABEL]
        .groupby("leakage_group_id")
        .size()
        .max()
    )

    if pos_groups != EXPECTED_POS_GROUPS:
        errors.append(f"positive_leakage_groups {pos_groups} != {EXPECTED_POS_GROUPS}")
    if neg_groups != EXPECTED_NEG_GROUPS:
        errors.append(f"negative_leakage_groups {neg_groups} != {EXPECTED_NEG_GROUPS}")
    if pos_largest != EXPECTED_LARGEST_POS_GROUP:
        errors.append(f"largest_positive_group {pos_largest} != {EXPECTED_LARGEST_POS_GROUP}")
    if neg_largest != EXPECTED_LARGEST_NEG_GROUP:
        errors.append(f"largest_negative_group {neg_largest} != {EXPECTED_LARGEST_NEG_GROUP}")

    manifest_lookup = manifest.set_index("source_record_id")
    mismatch_lg = 0
    for _, row in corpus.iterrows():
        sid = row["source_record_id"]
        if sid not in manifest_lookup.index:
            errors.append(f"corpus record not in working manifest: {sid}")
            break
        mrow = manifest_lookup.loc[sid]
        if str(mrow["leakage_group_id"]) != str(row["leakage_group_id"]):
            mismatch_lg += 1
    if mismatch_lg:
        errors.append(f"leakage_group_id mismatch vs working manifest: {mismatch_lg}")

    if errors:
        raise CorpusFreezeError("Freeze invariant failures:\n" + "\n".join(errors))

    return {
        "invariants_passed": True,
        "record_count": n,
        "positive_count": pos,
        "negative_count": neg,
        "positive_negative_ratio": round(neg / pos, 4),
        "positive_leakage_group_count": int(pos_groups),
        "negative_leakage_group_count": int(neg_groups),
        "largest_positive_group": pos_largest,
        "largest_negative_group": neg_largest,
        "holdout_excluded_manifest_count": holdout_in_manifest,
        "auxiliary_excluded_manifest_count": aux_in_manifest,
        "ham_spam_conflict_diagnostic_records": int(corpus["ham_spam_subtype_conflict_diagnostic"].sum()),
    }


def reproducibility_check(manifest: pd.DataFrame, conflict_ids: set[str]) -> dict[str, Any]:
    a = build_frozen_corpus_frame(manifest, conflict_record_ids=conflict_ids)
    b = build_frozen_corpus_frame(manifest, conflict_record_ids=conflict_ids)

    identical = a.equals(b)
    hash_a = hashlib.sha256(
        a.to_csv(index=False).encode("utf-8")
    ).hexdigest()
    hash_b = hashlib.sha256(
        b.to_csv(index=False).encode("utf-8")
    ).hexdigest()

    return {
        "deterministic_membership": identical,
        "deterministic_order": a["source_record_id"].tolist() == b["source_record_id"].tolist(),
        "deterministic_labels": a["binary_label"].equals(b["binary_label"]),
        "deterministic_leakage_groups": a["leakage_group_id"].equals(b["leakage_group_id"]),
        "in_memory_corpus_hash_run1": hash_a,
        "in_memory_corpus_hash_run2": hash_b,
        "hashes_identical": hash_a == hash_b,
        "status": "PASS" if identical and hash_a == hash_b else "FAIL",
    }


def git_provenance(project_root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {
            "git_commit": commit,
            "git_dirty_status": bool(dirty),
            "git_dirty_files_count": len([ln for ln in dirty.splitlines() if ln.strip()]),
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_commit": None, "git_dirty_status": None, "note": "Git metadata unavailable"}


def load_policy_references(project_root: Path) -> dict[str, Any]:
    leakage = _load_json(project_root / LEAKAGE_INTEGRATION_SUMMARY_REL)
    return {
        "leakage_policy_version": leakage.get("integration_version"),
        "positive_leakage_threshold": leakage["positive_policy"]["relationship_threshold"],
        "negative_leakage_threshold": leakage["negative_policy"]["relationship_threshold"],
        "positive_candidate_mechanism": leakage["positive_policy"]["candidate_mechanism"],
        "negative_candidate_mechanism": leakage["negative_policy"]["candidate_mechanism"],
        "language_policy_version": "exp01_nazario_language_v1",
        "exp01_reference": {
            "manifest_path": NAZARIO_LANGUAGE_MANIFEST_REL,
            "manifest_sha256": NAZARIO_LANGUAGE_MANIFEST_SHA256,
            "policy_version": EXP01_POLICY_VERSION,
        },
        "exp02_reference": {
            "final_threshold_assessment": EXP02_FINAL_ASSESSMENT_REL,
            "final_threshold_assessment_sha256": sha256_file(project_root / EXP02_FINAL_ASSESSMENT_REL),
            "candidate_recall_summary": EXP02_RECALL_SUMMARY_REL,
            "candidate_recall_summary_sha256": sha256_file(project_root / EXP02_RECALL_SUMMARY_REL),
        },
        "exp03_reference": {
            "final_threshold_assessment": EXP03_FINAL_ASSESSMENT_REL,
            "final_threshold_assessment_sha256": sha256_file(project_root / EXP03_FINAL_ASSESSMENT_REL),
            "candidate_recall_summary": EXP03_RECALL_SUMMARY_REL,
            "candidate_recall_summary_sha256": sha256_file(project_root / EXP03_RECALL_SUMMARY_REL),
        },
        "notebook03_design_reference": {
            "design_summary": DESIGN_SUMMARY_REL,
            "candidate_preview": CANDIDATE_PREVIEW_REL,
            "corpus_design_version": CORPUS_DESIGN_VERSION,
        },
    }


def write_freeze_report(
    project_root: Path,
    manifest_info: dict[str, Any],
    design_info: dict[str, Any],
    invariants: dict[str, Any],
    policy: dict[str, Any],
    corpus_sha: str,
    manifest_sha: str,
) -> None:
    pos_real = int(invariants.get("real_phishing_pool", 1437))
    content = f"""# Email Corpus v1 — Freeze Report

**Corpus version:** `{CORPUS_VERSION}`  
**Freeze status:** `{FREEZE_STATUS}`  
**Created (UTC):** {datetime.now(timezone.utc).isoformat()}

## Purpose

Email Corpus v1 freezes the approved Notebook 03 candidate research universe as an immutable,
provenance-preserving dataset for supervised baseline phishing-vs-non-phishing research.

Corpus v1 defines **membership** only. It is not a balanced training set, not a train/validation/test
partition, and not a feature-engineered modelling matrix.

## Inclusion criteria

Membership reproduces Notebook 03 without new eligibility rules:

- **PHISHING (1,493):** REAL_PHISHING_POOL (Nazario eligible English phishing) +
  SUPPLEMENTARY_PHISHING_POOL (PhishFuzzer CLEAR_PHISHING eligible English)
- **NON_PHISHING (63,099):** eligible English canonical negatives from CEAS-08, Enron, SpamAssassin, Ling

## Exclusion boundaries

Not included in Corpus v1:

| Category | Approx. count |
|----------|--------------:|
| HOLDOUT_OOD (Nigerian Fraud) | {invariants['holdout_excluded_manifest_count']} |
| AUXILIARY_ONLY (Phishing Validation) | {invariants['auxiliary_excluded_manifest_count']} |
| EXCLUDED / QUARANTINED / non-canonical duplicates | per Notebook 02 disposition |

## Composition

| Class | Count |
|-------|------:|
| PHISHING | {invariants['positive_count']} |
| NON_PHISHING | {invariants['negative_count']} |
| **Total** | **{invariants['record_count']}** |

Natural positive:negative ratio ≈ **1 : {invariants['positive_negative_ratio']}**

## Leakage-group preservation

Existing production `leakage_group_id` assignments are preserved unchanged.

| Class | Groups | Largest group |
|-------|-------:|--------------:|
| Positive | {invariants['positive_leakage_group_count']} | {invariants['largest_positive_group']} |
| Negative | {invariants['negative_leakage_group_count']} | {invariants['largest_negative_group']} |

Future partitions (Notebook 04) must keep all members of each leakage group in the same split.

## CEAS HAM/SPAM subtype diagnostic

{invariants['ham_spam_conflict_diagnostic_records']} CEAS-08 records involved in documented HAM/SPAM
subtype conflicts remain in Corpus v1. Both HAM and SPAM map to NON_PHISHING; this is a subtype-level
diagnostic issue, not a binary-target contradiction. Labels were not changed at freeze.

## Source-shortcut risk

Corpus v1 retains strong source/class association (Nazario/PhishFuzzer → PHISHING;
CEAS/Enron/SpamAssassin/Ling → NON_PHISHING). This is documented as a modelling risk for Notebook 04
split and evaluation design. No correction was applied during freeze.

## Schema and model-feature boundaries

| Role | Fields |
|------|--------|
| MODEL_INPUT | `subject_original`, `body_original` |
| TARGET | `binary_label` |
| SPLIT_CONTROL | `leakage_group_id`, `leakage_group_class`, `leakage_group_size`, `leakage_policy_version` |
| PROVENANCE_ONLY | source, pool, language evidence, eligibility metadata |
| DIAGNOSTIC_ONLY | `negative_subtype`, `ham_spam_subtype_conflict_diagnostic` |

Provenance/control fields must not be used as predictive features without explicit methodological justification.

## Reproducibility

| Artifact | SHA-256 |
|----------|---------|
| Input working manifest | `{manifest_info['sha256']}` |
| Frozen corpus | `{corpus_sha}` |
| Freeze manifest | `{manifest_sha}` |
| Notebook 03 design summary | `{design_info['design_summary_sha256']}` |

## Immutability policy

`email_corpus_v1.csv` is immutable after this freeze. Compatible minor metadata corrections may
create **Corpus v1.1**; membership or policy changes require **Corpus v2**.

## Known limitations

- Natural class imbalance (~1:42) preserved by design
- Positive-data sufficiency not yet evaluated
- Training-subset / class-ratio policy deferred to later experiments
- Source-shortcut risk requires split/evaluation-aware mitigation
- HAM/SPAM subtype conflicts retained with diagnostic flag only

## What Corpus v1 represents

- Approved eligible research universe after Notebook 02 preprocessing and validated leakage policies
- Basis for leakage-safe partition design in Notebook 04

## What Corpus v1 does not represent

- Balanced training set
- Final model training matrix
- Positive-sufficiency or class-ratio experimental outcome
"""
    (project_root / FREEZE_REPORT_REL).write_text(content, encoding="utf-8")


def freeze_email_corpus_v1(
    project_root: Path,
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    manifest = load_working_manifest(project_root)
    manifest_info = verify_input_state(project_root, manifest)
    design_info = verify_notebook03_design(project_root)
    conflict_ids = load_conflict_record_ids(project_root)
    policy_refs = load_policy_references(project_root)

    corpus = build_frozen_corpus_frame(manifest, conflict_record_ids=conflict_ids)
    repro = reproducibility_check(manifest, conflict_ids)
    if repro["status"] != "PASS":
        raise CorpusFreezeError("Reproducibility check failed")

    invariants = assert_freeze_invariants(
        corpus,
        manifest,
        design_info,
        design_info["candidate_preview_ids"],
    )

    created_at = datetime.now(timezone.utc).isoformat()
    git_info = git_provenance(project_root)

    freeze_manifest: dict[str, Any] = {
        "corpus_name": CORPUS_NAME,
        "corpus_version": CORPUS_VERSION,
        "freeze_status": FREEZE_STATUS,
        "created_at_utc": created_at,
        "record_count": invariants["record_count"],
        "positive_count": invariants["positive_count"],
        "negative_count": invariants["negative_count"],
        "positive_negative_ratio": invariants["positive_negative_ratio"],
        "input_working_manifest_path": manifest_info["path"],
        "input_working_manifest_sha256": manifest_info["sha256"],
        "corpus_path": CORPUS_REL,
        "unique_source_record_ids": invariants["record_count"],
        "positive_leakage_group_count": invariants["positive_leakage_group_count"],
        "negative_leakage_group_count": invariants["negative_leakage_group_count"],
        "largest_positive_leakage_group": invariants["largest_positive_group"],
        "largest_negative_leakage_group": invariants["largest_negative_group"],
        "positive_leakage_threshold": policy_refs["positive_leakage_threshold"],
        "negative_leakage_threshold": policy_refs["negative_leakage_threshold"],
        "positive_candidate_mechanism": policy_refs["positive_candidate_mechanism"],
        "negative_candidate_mechanism": policy_refs["negative_candidate_mechanism"],
        "language_policy_version": policy_refs["language_policy_version"],
        "leakage_policy_version": policy_refs["leakage_policy_version"],
        "exp01_evidence_reference": policy_refs["exp01_reference"],
        "exp02_evidence_reference": policy_refs["exp02_reference"],
        "exp03_evidence_reference": policy_refs["exp03_reference"],
        "notebook03_design_reference": policy_refs["notebook03_design_reference"],
        "holdout_excluded_count": invariants["holdout_excluded_manifest_count"],
        "auxiliary_excluded_count": invariants["auxiliary_excluded_manifest_count"],
        "field_roles": FIELD_ROLES,
        "non_model_feature_fields": [
            k for k, v in FIELD_ROLES.items() if v != "MODEL_INPUT" and v != "TARGET"
        ],
        "known_limitations": [
            "Natural class imbalance preserved (~1:42)",
            "Source-shortcut risk documented; not corrected at freeze",
            "HAM/SPAM subtype conflicts retained with diagnostic flag",
            "Training subset and class-ratio policy deferred",
            "No train/validation/test partitions in this freeze",
        ],
        "immutability_policy": (
            "email_corpus_v1.csv is immutable; compatible changes -> v1.1, material changes -> v2"
        ),
        "reproducibility_check": repro,
        **git_info,
    }

    summary = {
        "status": "EMAIL_CORPUS_V1_FROZEN",
        "corpus_version": CORPUS_VERSION,
        "corpus_path": CORPUS_REL,
        "corpus_manifest_path": CORPUS_MANIFEST_REL,
        "record_count": invariants["record_count"],
        "positive_count": invariants["positive_count"],
        "negative_count": invariants["negative_count"],
        "ratio": invariants["positive_negative_ratio"],
        "positive_groups": invariants["positive_leakage_group_count"],
        "negative_groups": invariants["negative_leakage_group_count"],
        "largest_positive_group": invariants["largest_positive_group"],
        "largest_negative_group": invariants["largest_negative_group"],
        "holdout_excluded": invariants["holdout_excluded_manifest_count"],
        "auxiliary_excluded": invariants["auxiliary_excluded_manifest_count"],
        "input_manifest_sha256": manifest_info["sha256"],
        "invariants_passed": True,
        "reproducibility_check": repro,
        "known_limitations": freeze_manifest["known_limitations"],
    }

    if write_outputs:
        corpus_path = project_root / CORPUS_REL
        manifest_path = project_root / CORPUS_MANIFEST_REL
        report_dir = project_root / REPORT_DIR_REL
        corpus_path.parent.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

        corpus.to_csv(corpus_path, index=False)
        corpus_sha = sha256_file(corpus_path)
        freeze_manifest["corpus_sha256"] = corpus_sha
        summary["corpus_sha256"] = corpus_sha

        manifest_path.write_text(
            json.dumps(freeze_manifest, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        manifest_sha = sha256_file(manifest_path)
        summary["corpus_manifest_sha256"] = manifest_sha

        write_freeze_report(
            project_root,
            manifest_info,
            design_info,
            invariants,
            policy_refs,
            corpus_sha,
            manifest_sha,
        )

        with (project_root / FREEZE_SUMMARY_REL).open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=True)

        summary["freeze_report"] = FREEZE_REPORT_REL
        summary["freeze_summary"] = FREEZE_SUMMARY_REL

    return summary
