"""Email corpus construction and leakage-safe preprocessing (Notebook 02)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EMAIL_DUP_NORM_VERSION = "email_dup_norm_v1"
QUALITY_RULE_VERSION = "email_quality_rules_v1"
LANGUAGE_POLICY_VERSION = "email_language_policy_v2"
NAZARIO_LANGUAGE_MANIFEST_REL = (
    "reports/email_preprocessing/experiments/exp01_nazario_language/nazario_language_manifest_v1.csv"
)
NAZARIO_LANGUAGE_MANIFEST_SHA256 = (
    "34c0ff455db4630aa915ed36564cd96021fed3b802d41a9840ce59cc532ac06a"
)
EXP01_POLICY_VERSION = "exp01_policy_v1"
EXP01_PREPROCESSING_VERSION = "exp01_detector_input_v1"
EXP01_DETECTOR_VERSION = "2.1.1"
PREVIOUS_REVIEW_REQUIRED_COUNT = 78601
NAZARIO_LANGUAGE_MANIFEST_ROWS = 1565
CANONICALIZATION_RULE_VERSION = "email_canonicalization_v1"
NEAR_DUP_CANDIDATE_VERSION = "email_near_dup_candidates_v1"
NEAR_DUP_CANDIDATE_MIN_JACCARD = 0.30
RANDOM_SEED = 42

PHISHFUZZER_AUDIT_MANIFEST_SHA256 = (
    "68e976356660bcf3eaf7e7657806bb472c1f11f810c5d67442de46dca30913b5"
)
EXPECTED_AUDIT_CATEGORY_COUNTS = {
    "CLEAR_PHISHING": 63,
    "LIKELY_PHISHING": 11,
    "GENERIC_SCAM_OR_FRAUD": 23,
    "GENERIC_SPAM": 13,
    "LEGITIMATE_OR_ARTIFACT": 1,
    "UNCERTAIN": 0,
}

FULL_ANALYSIS_NAMES = [
    "nazario",
    "phishfuzzer_original_seed_v1",
    "spamassassin",
    "ceas_08",
    "enron_csv",
    "ling",
    "nigerian_fraud",
    "phishing_validation_emails",
]

EXPECTED_SOURCE_SHA256: dict[str, str] = {
    "nazario": "b8fbc4158fbdfaff1ed98584c43d72e283c6352d7ade4d457d34c1d79488d184",
    "phishfuzzer_original_seed_v1": "394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765",
    "spamassassin": "3bfe8f8abff89f69a98456be50413c2fcb20a476141116dd84ee1507b980c00e",
    "ceas_08": "22375e7d5f5a8229dbe987914ee9b3705656c590038662a7df6054629b376074",
    "enron_csv": "11f28a5bdd3603f1829681ab6b55071b5f9af781b4e6694e39216b2996a96883",
    "ling": "9407c9e022accc6c831e54c5226b99b30ac4ae07682e63f5d483ed0ec17ff23c",
    "nigerian_fraud": "f5d6930763cae6feeae6484131c79655a7440abbb97d6f51eab757aea4e6ab4b",
    "phishing_validation_emails": "ad15f63cb8db2caaee33c442f1ff4488b9444530a4c42ab63bb580016b160bd3",
}

EXPECTED_ROW_COUNTS: dict[str, int] = {
    "nazario": 1565,
    "phishfuzzer_original_seed_v1": 3300,
    "spamassassin": 5809,
    "ceas_08": 39154,
    "enron_csv": 29767,
    "ling": 2859,
    "nigerian_fraud": 3332,
    "phishing_validation_emails": 2000,
}

SOURCE_PATHS: dict[str, str] = {
    "nazario": "datasets/raw/emails/Nazario.csv",
    "phishfuzzer_original_seed_v1": "datasets/raw/emails/PhishFuzzer_emails_original_seed_v1.json",
    "spamassassin": "datasets/raw/emails/SpamAssasin.csv",
    "ceas_08": "datasets/raw/emails/CEAS_08.csv",
    "enron_csv": "datasets/raw/emails/Enron.csv",
    "ling": "datasets/raw/emails/Ling.csv",
    "nigerian_fraud": "datasets/raw/emails/Nigerian_Fraud.csv",
    "phishing_validation_emails": "datasets/raw/emails/Phishing_validation_emails.csv",
}

SOURCE_FORMATS: dict[str, str] = {
    "nazario": "csv",
    "phishfuzzer_original_seed_v1": "json",
    "spamassassin": "csv",
    "ceas_08": "csv",
    "enron_csv": "csv",
    "ling": "csv",
    "nigerian_fraud": "csv",
    "phishing_validation_emails": "csv",
}

INDEPENDENCE_RANK = {
    "nazario": 1,
    "spamassassin": 2,
    "ceas_08": 2,
    "enron_csv": 2,
    "ling": 2,
    "nigerian_fraud": 3,
    "phishfuzzer_original_seed_v1": 4,
    "phishing_validation_emails": 5,
}

SEMANTIC_CONFLICT_PAIRS = {
    frozenset({"phishing", "legitimate"}),
    frozenset({"phishing", "spam"}),
    frozenset({"legitimate", "spam"}),
    frozenset({"phishing", "fraud_scam"}),
    frozenset({"legitimate", "fraud_scam"}),
    frozenset({"spam", "fraud_scam"}),
    frozenset({"phishing", "phishing_candidate"}),
    frozenset({"phishing_candidate", "legitimate"}),
    frozenset({"phishing_candidate", "spam"}),
}

NAZARIO_ARTIFACT_RULES = [
    {
        "rule_id": "nazario_artifact_v1_dont_delete_folder",
        "rule_version": "1.0.0",
        "pattern_or_logic": (
            "conservative_normalize(subject) contains both "
            "'don't delete this message' and 'folder internal data'"
        ),
        "reason": "High-confidence mailbox/folder system artifact observed in Notebook 01",
        "auto_exclusion_approved": True,
    },
]

HTML_PATTERN = re.compile(r"<\s*(html|body|head|table|div|span|a\s|br\s*/?)\b", re.IGNORECASE)


class PreprocessingStop(Exception):
    """Deterministic stop condition for Notebook 02."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: object) -> str:
    text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def conservative_normalize(text: object) -> str:
    raw = safe_text(text)
    normalized = unicodedata.normalize("NFKC", raw).casefold()
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def preview_text(text: object, limit: int = 240) -> str:
    raw = safe_text(text).replace("\n", " ")
    if len(raw) <= limit:
        return raw
    return raw[: limit - 3] + "..."


def flags_to_json(flags: list[str]) -> str:
    return json.dumps(sorted(set(flags)), ensure_ascii=True)


def parse_flags_json(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return list(value)
    return json.loads(str(value))


def load_registry(project_root: Path) -> pd.DataFrame:
    registry_path = project_root / "reports/email_dataset_study/dataset_registry.csv"
    if registry_path.exists():
        return pd.read_csv(registry_path)
    rows = [
        {"dataset_name": name, "path": SOURCE_PATHS[name], "format": SOURCE_FORMATS[name]}
        for name in FULL_ANALYSIS_NAMES
    ]
    return pd.DataFrame(rows)


def verify_raw_sources(project_root: Path) -> dict[str, Any]:
    results: dict[str, Any] = {"sources": {}, "status": "ok", "errors": []}
    for name in FULL_ANALYSIS_NAMES:
        rel = SOURCE_PATHS[name]
        path = project_root / rel
        entry: dict[str, Any] = {
            "dataset_name": name,
            "path": rel,
            "exists": path.exists(),
        }
        if not path.exists():
            entry["status"] = "missing"
            results["errors"].append(f"Missing required source: {name} -> {rel}")
            results["status"] = "stop"
            results["sources"][name] = entry
            continue

        actual_sha = sha256_file(path)
        expected_sha = EXPECTED_SOURCE_SHA256[name]
        entry["sha256"] = actual_sha
        entry["expected_sha256"] = expected_sha
        entry["sha256_match"] = actual_sha == expected_sha
        if not entry["sha256_match"]:
            results["errors"].append(
                f"SHA-256 mismatch for {name}: expected {expected_sha}, got {actual_sha}"
            )
            results["status"] = "stop"

        if SOURCE_FORMATS[name] == "json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                results["errors"].append(f"{name}: expected JSON list")
                results["status"] = "stop"
            df = pd.DataFrame(payload)
        else:
            df = pd.read_csv(path, low_memory=False)

        entry["n_rows"] = int(len(df))
        entry["expected_n_rows"] = EXPECTED_ROW_COUNTS[name]
        entry["row_count_match"] = entry["n_rows"] == entry["expected_n_rows"]
        entry["columns"] = list(df.columns)
        if not entry["row_count_match"]:
            results["errors"].append(
                f"Row count mismatch for {name}: expected {EXPECTED_ROW_COUNTS[name]}, got {entry['n_rows']}"
            )
            results["status"] = "stop"
        entry["status"] = "ok" if results["status"] == "ok" else "failed"
        results["sources"][name] = entry
    return results


def load_full_analysis_frames(project_root: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for name in FULL_ANALYSIS_NAMES:
        path = project_root / SOURCE_PATHS[name]
        if SOURCE_FORMATS[name] == "json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            frames[name] = pd.DataFrame(payload)
        else:
            frames[name] = pd.read_csv(path, low_memory=False)
    return frames


def validate_phishfuzzer_audit_manifest(project_root: Path) -> dict[str, Any]:
    manifest_path = project_root / "datasets/processed/emails/email_phishfuzzer_audit_manifest_v1.csv"
    result: dict[str, Any] = {
        "path": str(manifest_path.relative_to(project_root)).replace("\\", "/"),
        "status": "ok",
        "errors": [],
    }
    if not manifest_path.exists():
        result["status"] = "stop"
        result["errors"].append("Audit manifest missing")
        return result

    file_sha = sha256_file(manifest_path)
    result["file_sha256"] = file_sha
    result["expected_file_sha256"] = PHISHFUZZER_AUDIT_MANIFEST_SHA256
    result["file_sha256_match"] = file_sha == PHISHFUZZER_AUDIT_MANIFEST_SHA256
    if not result["file_sha256_match"]:
        result["status"] = "stop"
        result["errors"].append("Audit manifest SHA-256 mismatch")

    manifest = pd.read_csv(manifest_path)
    result["n_rows"] = int(len(manifest))
    result["n_unique_source_record_id"] = int(manifest["source_record_id"].nunique())
    result["n_unique_source_original_index"] = int(manifest["source_original_index"].nunique())
    for field, expected in [
        ("n_rows", 111),
        ("n_unique_source_record_id", 111),
        ("n_unique_source_original_index", 111),
    ]:
        if result[field] != expected:
            result["status"] = "stop"
            result["errors"].append(f"{field} expected {expected}, got {result[field]}")

    category_counts = manifest["audit_category"].value_counts().to_dict()
    result["category_counts"] = {str(k): int(v) for k, v in category_counts.items()}
    for category, expected in EXPECTED_AUDIT_CATEGORY_COUNTS.items():
        actual = int(category_counts.get(category, 0))
        if actual != expected:
            result["status"] = "stop"
            result["errors"].append(
                f"Category count mismatch for {category}: expected {expected}, got {actual}"
            )

    pf = load_full_analysis_frames(project_root)["phishfuzzer_original_seed_v1"]
    hash_matches = 0
    hash_rows: list[dict[str, Any]] = []
    for _, row in manifest.iterrows():
        idx = int(row["source_original_index"])
        raw = pf.iloc[idx]
        subject = safe_text(raw.get("Subject"))
        body = safe_text(raw.get("Body"))
        subj_hash = sha256_text(subject)
        body_hash = sha256_text(body)
        combined_hash = sha256_text(subject + "\n" + body)
        match = (
            subj_hash == row["subject_content_hash"]
            and body_hash == row["body_content_hash"]
            and combined_hash == row["combined_content_hash"]
        )
        if match:
            hash_matches += 1
        hash_rows.append(
            {
                "source_record_id": row["source_record_id"],
                "content_hash_match": match,
            }
        )
    result["content_hash_matches"] = hash_matches
    result["content_hash_total"] = int(len(manifest))
    result["content_hash_match_rate"] = hash_matches / len(manifest) if len(manifest) else 0.0
    if hash_matches != len(manifest):
        result["status"] = "stop"
        result["errors"].append(
            f"Content hash validation failed: {hash_matches}/{len(manifest)} matches"
        )
    result["audit_version"] = str(manifest["audit_version"].iloc[0])
    result["manifest"] = manifest
    result["hash_rows"] = pd.DataFrame(hash_rows)
    return result


def is_nazario_attributed_source(source_value: object) -> bool:
    return conservative_normalize(source_value).startswith("nazario")


def compute_quality_flags(
    subject: object,
    body: object,
    sender: object,
    receiver: object,
) -> tuple[list[str], str | None, str | None]:
    flags: list[str] = []
    auto_exclude_reason: str | None = None
    review_reason: str | None = None

    subj = safe_text(subject)
    bod = safe_text(body)
    subj_norm = conservative_normalize(subj)
    bod_norm = conservative_normalize(bod)

    if subj_norm == "":
        flags.append("MISSING_SUBJECT")
    if conservative_normalize(sender) == "":
        flags.append("MISSING_SENDER")
    if conservative_normalize(receiver) == "":
        flags.append("MISSING_RECEIVER")
    if bod_norm == "":
        flags.append("EMPTY_BODY")
    if subj_norm == "" and bod_norm == "":
        flags.append("EMPTY_MEANINGFUL_CONTENT")
        auto_exclude_reason = "EMPTY_MEANINGFUL_CONTENT"
    if 0 < len(bod_norm) < 15:
        flags.append("SHORT_BODY")
    if len(bod) > 100_000 or len(subj) + len(bod) > 150_000:
        flags.append("EXTREME_LENGTH")

    raw_combined = subj + bod
    if "\ufffd" in raw_combined or "�" in raw_combined:
        flags.append("ENCODING_ANOMALY")
        review_reason = "ENCODING_ANOMALY_REVIEW"
    if re.search(r"\s{5,}", raw_combined):
        flags.append("UNUSUAL_SPACING")
    if HTML_PATTERN.search(raw_combined):
        flags.append("HTML_PRESENT")

    return flags, auto_exclude_reason, review_reason


def assign_language_evidence(
    source_dataset: str,
    explicit_language: object | None = None,
    source_original_label: object | None = None,
) -> tuple[str, str, str | None, str]:
    """Return language code, evidence source, optional review reason, confidence label."""
    if source_dataset == "phishfuzzer_original_seed_v1":
        lang = conservative_normalize(explicit_language)
        if lang in {"", "unknown", "nan"}:
            return "und", "UNKNOWN", "LANGUAGE_UNKNOWN", "unknown"
        return lang, "EXPLICIT_RECORD_METADATA", None, "high"

    if source_dataset in {"spamassassin", "ceas_08", "ling"}:
        return "en", "SOURCE_LEVEL_DOCUMENTATION", None, "SOURCE_LEVEL"

    if source_dataset == "enron_csv":
        label_text = conservative_normalize(source_original_label)
        if label_text == "0":
            return "en", "SOURCE_LEVEL_DOCUMENTATION", None, "SOURCE_LEVEL"
        if label_text == "1":
            return "und", "UNKNOWN", None, "unknown"

    if source_dataset == "nazario":
        return "und", "UNKNOWN", None, "unknown"

    return "und", "UNKNOWN", "LANGUAGE_UNKNOWN", "unknown"


def map_manifest_confidence(confidence_type: object) -> str:
    mapping = {
        "validated_high_confidence": "high",
        "validated_non_english": "high",
        "validated_policy": "high",
        "review_resolved": "review_resolved",
        "review_override": "review_override",
        "insufficient_evidence": "unknown",
    }
    key = conservative_normalize(confidence_type)
    return mapping.get(key, "unknown")


def load_nazario_language_manifest(project_root: Path) -> pd.DataFrame:
    path = project_root / NAZARIO_LANGUAGE_MANIFEST_REL
    if not path.exists():
        raise PreprocessingStop(
            {
                "status": "stop",
                "reason": "NAZARIO_LANGUAGE_MANIFEST_MISSING",
                "path": str(path),
            }
        )

    file_sha256 = sha256_file(path)
    if file_sha256 != NAZARIO_LANGUAGE_MANIFEST_SHA256:
        raise PreprocessingStop(
            {
                "status": "stop",
                "reason": "NAZARIO_LANGUAGE_MANIFEST_HASH_MISMATCH",
                "path": str(path),
                "expected_sha256": NAZARIO_LANGUAGE_MANIFEST_SHA256,
                "actual_sha256": file_sha256,
            }
        )

    manifest = pd.read_csv(path)
    row_count = int(len(manifest))
    unique_ids = int(manifest["source_record_id"].nunique())
    decision_counts = manifest["final_language_decision"].value_counts().astype(int).to_dict()
    expected_decisions = {"ENGLISH": 1451, "NON_ENGLISH": 108, "UNRESOLVED": 6}
    if row_count != NAZARIO_LANGUAGE_MANIFEST_ROWS or unique_ids != NAZARIO_LANGUAGE_MANIFEST_ROWS:
        raise PreprocessingStop(
            {
                "status": "stop",
                "reason": "NAZARIO_LANGUAGE_MANIFEST_ROW_COUNT_MISMATCH",
                "row_count": row_count,
                "unique_source_record_id": unique_ids,
                "expected_rows": NAZARIO_LANGUAGE_MANIFEST_ROWS,
            }
        )
    if decision_counts != expected_decisions:
        raise PreprocessingStop(
            {
                "status": "stop",
                "reason": "NAZARIO_LANGUAGE_MANIFEST_DECISION_MISMATCH",
                "decision_counts": decision_counts,
                "expected_decision_counts": expected_decisions,
            }
        )

    return manifest


def apply_nazario_language_manifest(
    records: pd.DataFrame,
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    records = records.copy()
    nazario_mask = records["source_dataset"].eq("nazario")
    nazario_records = records.loc[nazario_mask, ["source_record_id", "eligibility_status"]].copy()
    merged = nazario_records.merge(
        manifest[
            [
                "source_record_id",
                "final_language_decision",
                "detector_language",
                "language_evidence_source",
                "language_confidence_type",
                "decision_basis",
            ]
        ],
        on="source_record_id",
        how="left",
        validate="one_to_one",
    )

    unmatched = int(merged["final_language_decision"].isna().sum())
    duplicate_ids = int(merged["source_record_id"].duplicated().sum())
    matched = int(len(merged) - unmatched)
    audit = {
        "nazario_raw_records": int(nazario_mask.sum()),
        "manifest_rows": int(len(manifest)),
        "matched_records": matched,
        "unmatched_records": unmatched,
        "duplicate_manifest_ids": duplicate_ids,
        "manifest_sha256": NAZARIO_LANGUAGE_MANIFEST_SHA256,
        "manifest_path": NAZARIO_LANGUAGE_MANIFEST_REL,
        "final_language_decision_counts": (
            manifest["final_language_decision"].value_counts().astype(int).to_dict()
        ),
    }
    if unmatched or duplicate_ids or matched != NAZARIO_LANGUAGE_MANIFEST_ROWS:
        raise PreprocessingStop(
            {
                "status": "stop",
                "reason": "NAZARIO_LANGUAGE_MANIFEST_JOIN_FAILED",
                **audit,
            }
        )

    def resolve_language(row: pd.Series) -> str:
        decision = row["final_language_decision"]
        if decision == "ENGLISH":
            return "en"
        if decision == "NON_ENGLISH":
            detected = row["detector_language"]
            if pd.isna(detected) or conservative_normalize(detected) in {"", "nan"}:
                return "und"
            return conservative_normalize(detected)
        return "und"

    merged["resolved_language"] = merged.apply(resolve_language, axis=1)
    merged["resolved_confidence"] = merged["language_confidence_type"].map(map_manifest_confidence)

    manifest_by_id = merged.set_index("source_record_id")
    for idx in records.index[nazario_mask]:
        sid = records.at[idx, "source_record_id"]
        row = manifest_by_id.loc[sid]
        records.at[idx, "language"] = row["resolved_language"]
        records.at[idx, "language_evidence_source"] = row["language_evidence_source"]
        records.at[idx, "language_confidence"] = row["resolved_confidence"]

        decision = row["final_language_decision"]
        if decision in {"NON_ENGLISH", "UNRESOLVED"} and records.at[idx, "eligibility_status"] == "ELIGIBLE":
            records.at[idx, "eligibility_status"] = "EXCLUDED"
            records.at[idx, "primary_disposition_reason"] = (
                "CONFIRMED_NON_ENGLISH" if decision == "NON_ENGLISH" else "LANGUAGE_UNRESOLVED"
            )

    return records, audit


def apply_enron_spam_language_policy(records: pd.DataFrame) -> pd.DataFrame:
    records = records.copy()
    mask = records["source_dataset"].eq("enron_csv") & records["semantic_class"].eq("spam")
    eligible = mask & records["eligibility_status"].eq("ELIGIBLE")
    records.loc[eligible, "eligibility_status"] = "EXCLUDED"
    records.loc[eligible, "primary_disposition_reason"] = "ENRON_SPAM_LANGUAGE_NOT_APPROVED"
    return records


def apply_nazario_artifact_rules(
    records: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matches: list[dict[str, Any]] = []
    for rule in NAZARIO_ARTIFACT_RULES:
        rule_id = rule["rule_id"]
        if rule_id == "nazario_artifact_v1_dont_delete_folder":
            mask = records["source_dataset"].eq("nazario") & records["subject_original"].map(
                lambda s: (
                    "don't delete this message" in conservative_normalize(s)
                    and "folder internal data" in conservative_normalize(s)
                )
            )
        else:
            mask = pd.Series(False, index=records.index)

        matched = records.loc[mask]
        sample_rows = matched.head(3)
        for _, row in sample_rows.iterrows():
            matches.append(
                {
                    "rule_id": rule_id,
                    "rule_version": rule["rule_version"],
                    "pattern_or_logic": rule["pattern_or_logic"],
                    "reason": rule["reason"],
                    "matched_count": int(mask.sum()),
                    "sample_email_id": row["email_id"],
                    "sample_subject_preview": preview_text(row["subject_original"], 120),
                    "auto_exclusion_approved": rule["auto_exclusion_approved"],
                }
            )

        if rule["auto_exclusion_approved"]:
            records.loc[mask, "eligibility_status"] = "EXCLUDED"
            records.loc[mask, "primary_disposition_reason"] = "SYSTEM_ARTIFACT"
        else:
            review_mask = mask & records["eligibility_status"].isin(["", "ELIGIBLE", "REVIEW_REQUIRED"])
            records.loc[review_mask, "eligibility_status"] = "REVIEW_REQUIRED"
            records.loc[review_mask, "primary_disposition_reason"] = "SYSTEM_ARTIFACT_REVIEW"

    return records, pd.DataFrame(matches)


def build_canonical_records(
    frames: dict[str, pd.DataFrame],
    audit_manifest: pd.DataFrame,
) -> pd.DataFrame:
    audit_by_index = audit_manifest.set_index("source_original_index", drop=False)
    rows: list[dict[str, Any]] = []

    def base_record(
        source_dataset: str,
        idx: int,
        source_original_label: object,
        subject: object,
        body: object,
        sender: object = "",
        receiver: object = "",
        date: object = "",
        year: object = "",
        urls: object = "",
        attachments: object = "",
        explicit_language: object = None,
        audit_category: object = "",
        audit_reason: object = "",
        phishing_mechanisms: object = "",
        provenance_type: str = "unknown",
        collection_context: str = "unknown",
        source_lineage: str = "",
        semantic_class: str = "",
        candidate_binary_label: object = "",
        eligibility_status: str = "ELIGIBLE",
        primary_disposition_reason: str = "",
    ) -> dict[str, Any]:
        flags, auto_exclude_reason, review_reason = compute_quality_flags(
            subject, body, sender, receiver
        )
        language, language_evidence_source, language_review, language_confidence = assign_language_evidence(
            source_dataset, explicit_language, source_original_label
        )
        if auto_exclude_reason:
            eligibility_status = "EXCLUDED"
            primary_disposition_reason = auto_exclude_reason
        elif language_review and eligibility_status == "ELIGIBLE":
            eligibility_status = "REVIEW_REQUIRED"
            primary_disposition_reason = language_review

        subj = safe_text(subject)
        bod = safe_text(body)
        return {
            "email_id": f"{source_dataset}:{idx:06d}",
            "source_dataset": source_dataset,
            "source_record_id": f"{source_dataset}:{idx:06d}",
            "source_original_label": safe_text(source_original_label),
            "semantic_class": semantic_class,
            "candidate_binary_label": candidate_binary_label,
            "provenance_type": provenance_type,
            "collection_context": collection_context,
            "source_lineage": source_lineage,
            "language": language,
            "language_evidence_source": language_evidence_source,
            "language_confidence": language_confidence,
            "subject_original": subj,
            "body_original": bod,
            "sender_original": safe_text(sender),
            "receiver_original": safe_text(receiver),
            "date_original": safe_text(date),
            "year": safe_text(year),
            "urls_original": safe_text(urls),
            "attachments_original": safe_text(attachments),
            "eligibility_status": eligibility_status,
            "primary_disposition_reason": primary_disposition_reason,
            "quality_flags": flags_to_json(flags),
            "raw_content_hash": sha256_text(subj + "\n" + bod),
            "normalized_content_hash": sha256_text(
                conservative_normalize(subj) + "\n" + conservative_normalize(bod)
            ),
            "exact_duplicate_group_id": "",
            "cross_source_duplicate_group_id": "",
            "near_duplicate_group_id": "",
            "campaign_group_id": "",
            "leakage_group_id": "",
            "leakage_group_class": "",
            "leakage_group_size": "",
            "leakage_policy_version": "",
            "audit_category": safe_text(audit_category),
            "audit_reason": safe_text(audit_reason),
            "phishing_mechanisms": safe_text(phishing_mechanisms),
            "dataset_version": "raw_immutable_v1",
            "is_canonical": True,
            "canonical_of_email_id": "",
        }

    nazario = frames["nazario"]
    for idx, row in enumerate(nazario.to_dict("records")):
        rows.append(
            base_record(
                "nazario",
                idx,
                row.get("label"),
                row.get("subject"),
                row.get("body"),
                sender=row.get("sender"),
                receiver=row.get("receiver"),
                date=row.get("date"),
                urls=row.get("urls"),
                semantic_class="phishing",
                candidate_binary_label=1,
                provenance_type="historical_phishing_corpus",
                collection_context="curated_phishing_corpus",
            )
        )

    pf = frames["phishfuzzer_original_seed_v1"]
    for idx_int, row in enumerate(pf.to_dict("records")):
        type_value = safe_text(row.get("Type"))
        source_value = row.get("Source")
        nazario_attr = is_nazario_attributed_source(source_value)
        pf_fields = {
            "subject": row.get("Subject"),
            "body": row.get("Body"),
            "sender": row.get("Sender"),
            "urls": row.get("URL"),
            "attachments": row.get("File"),
            "explicit_language": row.get("Language"),
            "year": row.get("Year"),
        }
        if type_value == "Phishing" and nazario_attr:
            rec = base_record(
                "phishfuzzer_original_seed_v1",
                idx_int,
                type_value,
                pf_fields["subject"],
                pf_fields["body"],
                sender=pf_fields["sender"],
                urls=pf_fields["urls"],
                attachments=pf_fields["attachments"],
                explicit_language=pf_fields["explicit_language"],
                year=pf_fields["year"],
                semantic_class="phishing",
                candidate_binary_label=1,
                provenance_type="derived_from_source",
                collection_context="synthetic_or_curated_seed",
                source_lineage="Nazario",
                eligibility_status="EXCLUDED",
                primary_disposition_reason="NAZARIO_DERIVED_NOT_INDEPENDENT",
            )
        elif type_value == "Phishing" and not nazario_attr:
            audit = audit_by_index.loc[idx_int]
            category = audit["audit_category"]
            mechanisms = audit.get("phishing_mechanisms", "")
            reason = audit.get("audit_reason", "")
            common_kwargs = {
                "sender": pf_fields["sender"],
                "urls": pf_fields["urls"],
                "attachments": pf_fields["attachments"],
                "explicit_language": pf_fields["explicit_language"],
                "year": pf_fields["year"],
                "audit_category": category,
                "audit_reason": reason,
                "phishing_mechanisms": mechanisms,
                "provenance_type": "synthetic_or_curated",
                "collection_context": "synthetic_or_curated_seed",
            }
            if category == "CLEAR_PHISHING":
                rec = base_record(
                    "phishfuzzer_original_seed_v1",
                    idx_int,
                    type_value,
                    pf_fields["subject"],
                    pf_fields["body"],
                    semantic_class="phishing",
                    candidate_binary_label=1,
                    **common_kwargs,
                )
            elif category == "LIKELY_PHISHING":
                rec = base_record(
                    "phishfuzzer_original_seed_v1",
                    idx_int,
                    type_value,
                    pf_fields["subject"],
                    pf_fields["body"],
                    semantic_class="phishing_candidate",
                    candidate_binary_label="",
                    eligibility_status="QUARANTINED",
                    primary_disposition_reason="LIKELY_PHISHING",
                    **common_kwargs,
                )
            elif category == "GENERIC_SCAM_OR_FRAUD":
                rec = base_record(
                    "phishfuzzer_original_seed_v1",
                    idx_int,
                    type_value,
                    pf_fields["subject"],
                    pf_fields["body"],
                    semantic_class="fraud_scam",
                    candidate_binary_label=0,
                    eligibility_status="EXCLUDED",
                    primary_disposition_reason="GENERIC_SCAM_OR_FRAUD",
                    **common_kwargs,
                )
            elif category == "GENERIC_SPAM":
                rec = base_record(
                    "phishfuzzer_original_seed_v1",
                    idx_int,
                    type_value,
                    pf_fields["subject"],
                    pf_fields["body"],
                    semantic_class="spam",
                    candidate_binary_label=0,
                    eligibility_status="EXCLUDED",
                    primary_disposition_reason="GENERIC_SPAM",
                    **common_kwargs,
                )
            elif category == "LEGITIMATE_OR_ARTIFACT":
                rec = base_record(
                    "phishfuzzer_original_seed_v1",
                    idx_int,
                    type_value,
                    pf_fields["subject"],
                    pf_fields["body"],
                    semantic_class="legitimate",
                    candidate_binary_label=0,
                    eligibility_status="EXCLUDED",
                    primary_disposition_reason="LEGITIMATE_OR_ARTIFACT",
                    **common_kwargs,
                )
            else:
                rec = base_record(
                    "phishfuzzer_original_seed_v1",
                    idx_int,
                    type_value,
                    pf_fields["subject"],
                    pf_fields["body"],
                    semantic_class="unknown",
                    candidate_binary_label="",
                    eligibility_status="QUARANTINED",
                    primary_disposition_reason="UNCERTAIN",
                    **common_kwargs,
                )
        elif type_value == "Valid":
            rec = base_record(
                "phishfuzzer_original_seed_v1",
                idx_int,
                type_value,
                pf_fields["subject"],
                pf_fields["body"],
                sender=pf_fields["sender"],
                urls=pf_fields["urls"],
                attachments=pf_fields["attachments"],
                explicit_language=pf_fields["explicit_language"],
                year=pf_fields["year"],
                semantic_class="legitimate",
                candidate_binary_label=0,
                eligibility_status="EXCLUDED",
                primary_disposition_reason="PHISHFUZZER_VALID_NOT_IN_V1_SCOPE",
                provenance_type="synthetic_or_curated",
                collection_context="synthetic_or_curated_seed",
            )
        elif type_value == "Spam":
            rec = base_record(
                "phishfuzzer_original_seed_v1",
                idx_int,
                type_value,
                pf_fields["subject"],
                pf_fields["body"],
                sender=pf_fields["sender"],
                urls=pf_fields["urls"],
                attachments=pf_fields["attachments"],
                explicit_language=pf_fields["explicit_language"],
                year=pf_fields["year"],
                semantic_class="spam",
                candidate_binary_label=0,
                eligibility_status="EXCLUDED",
                primary_disposition_reason="PHISHFUZZER_SPAM_NOT_IN_V1_SCOPE",
                provenance_type="synthetic_or_curated",
                collection_context="synthetic_or_curated_seed",
            )
        else:
            rec = base_record(
                "phishfuzzer_original_seed_v1",
                idx_int,
                type_value,
                pf_fields["subject"],
                pf_fields["body"],
                sender=pf_fields["sender"],
                urls=pf_fields["urls"],
                attachments=pf_fields["attachments"],
                explicit_language=pf_fields["explicit_language"],
                year=pf_fields["year"],
                semantic_class="unknown",
                candidate_binary_label="",
                eligibility_status="REVIEW_REQUIRED",
                primary_disposition_reason="UNKNOWN_PHISHFUZZER_TYPE",
                provenance_type="synthetic_or_curated",
                collection_context="synthetic_or_curated_seed",
            )
        rows.append(rec)

    for name in ["spamassassin", "ceas_08", "enron_csv", "ling"]:
        df = frames[name]
        for idx, row in enumerate(df.to_dict("records")):
            label = row.get("label")
            label_int = int(label) if pd.notna(label) else -1
            if label_int == 0:
                semantic_class = "legitimate"
                candidate_binary_label = 0
            elif label_int == 1:
                semantic_class = "spam"
                candidate_binary_label = 0
            else:
                semantic_class = "unknown"
                candidate_binary_label = ""
            rows.append(
                base_record(
                    name,
                    idx,
                    label,
                    row.get("subject"),
                    row.get("body"),
                    sender=row.get("sender", ""),
                    receiver=row.get("receiver", ""),
                    date=row.get("date", ""),
                    urls=row.get("urls", ""),
                    semantic_class=semantic_class,
                    candidate_binary_label=candidate_binary_label,
                    provenance_type="historical_ham_spam_corpus",
                    collection_context="historical_ham_spam_corpus",
                )
            )

    nf = frames["nigerian_fraud"]
    for idx, row in enumerate(nf.to_dict("records")):
        rows.append(
            base_record(
                "nigerian_fraud",
                idx,
                row.get("label"),
                row.get("subject"),
                row.get("body"),
                sender=row.get("sender"),
                receiver=row.get("receiver"),
                date=row.get("date"),
                urls=row.get("urls"),
                semantic_class="fraud_scam",
                candidate_binary_label=0,
                eligibility_status="HOLDOUT_OOD",
                primary_disposition_reason="FRAUD_OOD_HOLDOUT",
                provenance_type="historical_fraud_scam_corpus",
                collection_context="historical_fraud_scam_corpus",
            )
        )

    val = frames["phishing_validation_emails"]
    for idx, row in enumerate(val.to_dict("records")):
        email_type = safe_text(row.get("Email Type"))
        if email_type == "Phishing Email":
            semantic_class = "phishing"
            candidate_binary_label = 1
        elif email_type == "Safe Email":
            semantic_class = "legitimate"
            candidate_binary_label = 0
        else:
            semantic_class = "unknown"
            candidate_binary_label = ""
        rows.append(
            base_record(
                "phishing_validation_emails",
                idx,
                email_type,
                "",
                row.get("Email Text"),
                semantic_class=semantic_class,
                candidate_binary_label=candidate_binary_label,
                eligibility_status="AUXILIARY_ONLY",
                primary_disposition_reason="AUXILIARY_VALIDATION",
                provenance_type="unknown",
                collection_context="auxiliary_validation",
            )
        )

    records = pd.DataFrame(rows)

    pf_non_en = records[
        (records["source_dataset"] == "phishfuzzer_original_seed_v1")
        & records["audit_category"].eq("CLEAR_PHISHING")
        & records["language"].ne("en")
        & records["language"].ne("und")
    ]
    if len(pf_non_en):
        mask = records.index.isin(pf_non_en.index) & records["eligibility_status"].eq("ELIGIBLE")
        records.loc[mask, "eligibility_status"] = "EXCLUDED"
        records.loc[mask, "primary_disposition_reason"] = "CONFIRMED_NON_ENGLISH"

    records = apply_enron_spam_language_policy(records)

    return records


def duplicate_group_report(keys: pd.Series) -> dict[str, int]:
    counts = keys.value_counts()
    dup_groups = counts[counts > 1]
    extra = int(counts.sum() - len(counts))
    return {
        "total_rows": int(len(keys)),
        "unique_keys": int(keys.nunique()),
        "duplicate_rows_extra": extra,
        "duplicate_groups": int(len(dup_groups)),
        "max_group_size": int(dup_groups.max()) if len(dup_groups) else 1,
    }


def assign_within_source_duplicate_groups(records: pd.DataFrame, key_col: str, prefix: str) -> pd.DataFrame:
    group_ids = pd.Series("", index=records.index, dtype="object")
    for source, subset in records.groupby("source_dataset", sort=True):
        value_counts = subset[key_col].value_counts()
        dup_values = value_counts[value_counts > 1].index
        for value in dup_values:
            members = subset.index[subset[key_col] == value].tolist()
            group_id = f"{prefix}:{source}:{sha256_text(value)[:16]}"
            group_ids.loc[members] = group_id
    records[f"{prefix}_group_id"] = group_ids
    return records


def semantic_classes_conflict(a: str, b: str) -> bool:
    return frozenset({a, b}) in SEMANTIC_CONFLICT_PAIRS


def choose_canonical_member(group: pd.DataFrame) -> str:
    def rank_row(row: pd.Series) -> tuple:
        derived_penalty = 1 if row["primary_disposition_reason"] == "NAZARIO_DERIVED_NOT_INDEPENDENT" else 0
        independence = INDEPENDENCE_RANK.get(row["source_dataset"], 99)
        metadata_score = -(
            len(safe_text(row["sender_original"]))
            + len(safe_text(row["receiver_original"]))
            + len(safe_text(row["date_original"]))
            + len(safe_text(row["urls_original"]))
        )
        content_score = -(len(safe_text(row["subject_original"])) + len(safe_text(row["body_original"])))
        return (derived_penalty, independence, content_score, metadata_score, row["source_record_id"])

    ordered = group.copy()
    ordered["_rank"] = ordered.apply(rank_row, axis=1)
    ordered = ordered.sort_values("_rank")
    return str(ordered.iloc[0]["email_id"])


def analyze_duplicates(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    records = records.copy()
    records["raw_body_hash"] = records["body_original"].map(sha256_text)
    records["raw_subject_body_hash"] = records.apply(
        lambda r: sha256_text(safe_text(r["subject_original"]) + "\n" + safe_text(r["body_original"])),
        axis=1,
    )

    within_reports: dict[str, Any] = {}
    for source, subset in records.groupby("source_dataset"):
        within_reports[source] = {
            "raw_body": duplicate_group_report(subset["raw_body_hash"]),
            "raw_subject_body": duplicate_group_report(subset["raw_subject_body_hash"]),
            "normalized_subject_body": duplicate_group_report(subset["normalized_content_hash"]),
        }

    records = assign_within_source_duplicate_groups(
        records, "raw_subject_body_hash", "exact_within_source"
    )
    records = assign_within_source_duplicate_groups(
        records, "normalized_content_hash", "norm_within_source"
    )
    records["exact_duplicate_group_id"] = records["exact_within_source_group_id"]

    duplicate_rows: list[dict[str, Any]] = []
    cross_review_rows: list[dict[str, Any]] = []

    norm_groups = records[records["norm_within_source_group_id"] != ""].groupby(
        "normalized_content_hash", sort=True
    )
    cross_group_counter = 0
    for norm_hash, group in norm_groups:
        if len(group) < 2:
            continue
        sources = sorted(group["source_dataset"].unique().tolist())
        semantics = sorted(group["semantic_class"].unique().tolist())
        relationship = "within_source_duplicate"
        disposition = "CANONICALIZE_CANDIDATE"
        if len(sources) > 1:
            relationship = "cross_source_duplicate"
            if len(semantics) > 1 and any(
                semantic_classes_conflict(semantics[i], semantics[j])
                for i in range(len(semantics))
                for j in range(i + 1, len(semantics))
            ):
                relationship = "cross_source_semantic_conflict"
                disposition = "QUARANTINED"
                cross_group_counter += 1
                cross_group_id = f"cross_conflict:{cross_group_counter:06d}"
                records.loc[group.index, "cross_source_duplicate_group_id"] = cross_group_id
                records.loc[group.index, "eligibility_status"] = "QUARANTINED"
                records.loc[group.index, "primary_disposition_reason"] = "CROSS_SOURCE_SEMANTIC_CONFLICT"
                for _, row in group.iterrows():
                    cross_review_rows.append(
                        {
                            "review_id": f"conflict_{cross_group_id}_{row['email_id']}",
                            "review_type": "CROSS_SOURCE_SEMANTIC_CONFLICT",
                            "group_id": cross_group_id,
                            "normalized_content_hash": norm_hash,
                            "email_id": row["email_id"],
                            "source_dataset": row["source_dataset"],
                            "semantic_class": row["semantic_class"],
                            "source_original_label": row["source_original_label"],
                            "subject_preview": preview_text(row["subject_original"], 120),
                            "body_preview": preview_text(row["body_original"], 240),
                            "disposition": "QUARANTINED",
                            "notes": "Automatic quarantine; requires human review",
                        }
                    )
                continue
            elif group["primary_disposition_reason"].eq("NAZARIO_DERIVED_NOT_INDEPENDENT").any():
                relationship = "derived_copy"
                disposition = "PRESERVE_LINEAGE"
            else:
                disposition = "CANONICALIZE_CANDIDATE"
            cross_group_counter += 1
            cross_group_id = f"cross_dup:{cross_group_counter:06d}"
            records.loc[group.index, "cross_source_duplicate_group_id"] = cross_group_id
        else:
            cross_group_id = group["norm_within_source_group_id"].iloc[0]

        canonical_id = choose_canonical_member(group)
        for _, row in group.iterrows():
            is_canonical = row["email_id"] == canonical_id
            duplicate_rows.append(
                {
                    "group_id": cross_group_id,
                    "relationship_type": relationship,
                    "normalized_content_hash": norm_hash,
                    "email_id": row["email_id"],
                    "source_dataset": row["source_dataset"],
                    "semantic_class": row["semantic_class"],
                    "source_record_id": row["source_record_id"],
                    "is_canonical": is_canonical,
                    "canonical_email_id": canonical_id,
                    "disposition": disposition,
                    "group_size": int(len(group)),
                }
            )
            records.at[row.name, "is_canonical"] = is_canonical
            records.at[row.name, "canonical_of_email_id"] = "" if is_canonical else canonical_id
            if not is_canonical and disposition == "CANONICALIZE_CANDIDATE":
                if records.at[row.name, "eligibility_status"] == "ELIGIBLE":
                    records.at[row.name, "eligibility_status"] = "EXCLUDED"
                    records.at[row.name, "primary_disposition_reason"] = "NON_CANONICAL_DUPLICATE"

    duplicate_df = pd.DataFrame(duplicate_rows)
    cross_review_df = pd.DataFrame(cross_review_rows)
    summary = {"within_source": within_reports}
    return records, duplicate_df, cross_review_df, summary


def word_shingles(text: str, k: int = 5) -> set[str]:
    words = conservative_normalize(text).split()
    if len(words) < k:
        token = " ".join(words)
        return {f"__token__:{token}"} if token else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def minhash_signature(shingles: set[str], num_perm: int = 32) -> tuple[int, ...]:
    if not shingles:
        return tuple([2**63 - 1] * num_perm)
    sig: list[int] = []
    for seed in range(num_perm):
        min_hash = min((hash((seed, token)) & 0xFFFFFFFFFFFFFFFF for token in shingles))
        sig.append(min_hash)
    return tuple(sig)


def lsh_band_keys(signature: tuple[int, ...], bands: int = 8) -> list[tuple[int, tuple[int, ...]]]:
    if bands <= 0:
        return []
    rows_per_band = max(1, len(signature) // bands)
    keys: list[tuple[int, tuple[int, ...]]] = []
    for band_idx in range(bands):
        start = band_idx * rows_per_band
        end = start + rows_per_band if band_idx < bands - 1 else len(signature)
        keys.append((band_idx, signature[start:end]))
    return keys


def select_blocking_shingles(shingles: set[str], max_shingles: int = 64) -> list[str]:
    if not shingles:
        return []
    ordered = sorted(shingles)
    if len(ordered) <= max_shingles:
        return ordered
    step = max(1, len(ordered) // max_shingles)
    return ordered[::step][:max_shingles]


def candidate_pairs_from_index(
    idxs: list[int],
    shingle_map: dict[int, set[str]],
    *,
    min_shared_shingles: int = 3,
    max_posting_list: int = 20,
    max_rare_df: int = 8,
    max_pairs: int = 100_000,
    require_cross_source: bool = False,
    source_map: dict[int, str] | None = None,
) -> list[tuple[int, int, float]]:
    df_count: Counter[str] = Counter()
    selected: dict[int, list[str]] = {}
    for idx in idxs:
        shingles = select_blocking_shingles(shingle_map[idx], max_shingles=48)
        selected[idx] = shingles
        for shingle in set(shingles):
            df_count[shingle] += 1

    rare_shingles = {sh for sh, count in df_count.items() if 1 < count <= max_rare_df}
    posting: dict[str, list[int]] = defaultdict(list)
    for idx, shingles in selected.items():
        for shingle in set(shingles):
            if shingle in rare_shingles:
                posting[shingle].append(idx)

    pair_shared: Counter[tuple[int, int]] = Counter()
    for idx_list in posting.values():
        unique = sorted(set(idx_list))
        if len(unique) < 2 or len(unique) > max_posting_list:
            continue
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                a, b = unique[i], unique[j]
                if require_cross_source and source_map is not None:
                    if source_map[a] == source_map[b]:
                        continue
                pair_shared[(a, b)] += 1
                if len(pair_shared) > max_pairs * 4:
                    break
            if len(pair_shared) > max_pairs * 4:
                break
        if len(pair_shared) > max_pairs * 4:
            break

    results: list[tuple[int, int, float]] = []
    for (a, b), shared in pair_shared.most_common(max_pairs * 2):
        if shared < min_shared_shingles:
            continue
        sim = jaccard(shingle_map[a], shingle_map[b])
        if sim >= NEAR_DUP_CANDIDATE_MIN_JACCARD:
            results.append((a, b, sim))
        if len(results) >= max_pairs:
            break
    return results


def build_near_dup_shingle_map(eligible: pd.DataFrame) -> tuple[dict[int, set[str]], dict[int, str]]:
    shingle_map: dict[int, set[str]] = {}
    source_map: dict[int, str] = {}
    for idx, row in eligible.iterrows():
        text = safe_text(row["subject_original"]) + "\n" + safe_text(row["body_original"])
        shingle_map[idx] = word_shingles(text)
        source_map[idx] = str(row["source_dataset"])
    return shingle_map, source_map


def pairs_to_dataframe(
    eligible: pd.DataFrame,
    pairs: list[tuple[int, int, float]],
    *,
    scope: str,
    review_status: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for a, b, sim in pairs:
        row_a = eligible.loc[a]
        row_b = eligible.loc[b]
        pair_key = tuple(sorted((row_a["email_id"], row_b["email_id"])))
        if pair_key in seen:
            continue
        seen.add(pair_key)
        rows.append(
            {
                "pair_id": f"{scope}:{row_a['email_id']}::{row_b['email_id']}",
                "scope": scope,
                "source_dataset_a": row_a["source_dataset"],
                "source_dataset_b": row_b["source_dataset"],
                "email_id_a": row_a["email_id"],
                "email_id_b": row_b["email_id"],
                "semantic_class_a": row_a["semantic_class"],
                "semantic_class_b": row_b["semantic_class"],
                "jaccard_similarity": round(sim, 6),
                "subject_preview_a": preview_text(row_a["subject_original"], 120),
                "subject_preview_b": preview_text(row_b["subject_original"], 120),
                "body_preview_a": preview_text(row_a["body_original"], 240),
                "body_preview_b": preview_text(row_b["body_original"], 240),
                "review_status": review_status,
            }
        )
    return pd.DataFrame(rows)


def generate_near_duplicate_candidates(
    records: pd.DataFrame,
    *,
    cross_source: bool,
) -> pd.DataFrame:
    eligible = records[records["is_canonical"]].copy()
    shingle_map, source_map = build_near_dup_shingle_map(eligible)

    if not cross_source:
        all_pairs: list[tuple[int, int, float]] = []
        for _, subset in eligible.groupby("source_dataset"):
            idxs = subset.index.tolist()
            all_pairs.extend(
                candidate_pairs_from_index(
                    idxs,
                    shingle_map,
                    require_cross_source=False,
                )
            )
        return pairs_to_dataframe(
            eligible,
            all_pairs,
            scope="within_source",
            review_status="WITHIN_SOURCE_NEAR_DUP_CANDIDATE",
        )

    all_pairs = candidate_pairs_from_index(
        eligible.index.tolist(),
        shingle_map,
        require_cross_source=True,
        source_map=source_map,
    )
    return pairs_to_dataframe(
        eligible,
        all_pairs,
        scope="cross_source",
        review_status="CROSS_SOURCE_NEAR_DUP_REVIEW",
    )


def similarity_distribution_summary(pairs: pd.DataFrame) -> dict[str, Any]:
    if pairs.empty:
        return {"count": 0, "min": None, "max": None, "quantiles": {}}
    sims = pairs["jaccard_similarity"].astype(float)
    quantiles = sims.quantile([0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]).to_dict()
    return {
        "count": int(len(pairs)),
        "min": float(sims.min()),
        "max": float(sims.max()),
        "mean": float(sims.mean()),
        "quantiles": {str(k): float(v) for k, v in quantiles.items()},
    }


def sample_near_duplicate_review_pairs(
    within_pairs: pd.DataFrame,
    cross_pairs: pd.DataFrame,
    *,
    seed: int = RANDOM_SEED,
    target_per_scope: int = 30,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sampled: list[pd.DataFrame] = []

    for scope_name, pairs in [("within_source", within_pairs), ("cross_source", cross_pairs)]:
        if pairs.empty:
            continue
        sims = pairs["jaccard_similarity"].astype(float)
        quantiles = sims.quantile([0.0, 0.25, 0.5, 0.75, 1.0])
        bands = [
            ("q0_q25", quantiles.iloc[0], quantiles.iloc[1]),
            ("q25_q50", quantiles.iloc[1], quantiles.iloc[2]),
            ("q50_q75", quantiles.iloc[2], quantiles.iloc[3]),
            ("q75_q100", quantiles.iloc[3], quantiles.iloc[4]),
        ]
        per_band = max(1, target_per_scope // len(bands))
        for band_name, low, high in bands:
            if band_name == "q75_q100":
                band_df = pairs[(sims >= low) & (sims <= high)]
            else:
                band_df = pairs[(sims >= low) & (sims < high)]
            if band_df.empty:
                continue
            take = min(per_band, len(band_df))
            sampled_idx = rng.choice(band_df.index.to_numpy(), size=take, replace=False)
            part = band_df.loc[sampled_idx].copy()
            part["empirical_band"] = band_name
            part["scope_label"] = scope_name
            sampled.append(part)

    if not sampled:
        return pd.DataFrame(
            columns=[
                "pair_id",
                "scope",
                "jaccard_similarity",
                "empirical_band",
                "scope_label",
                "human_review_label",
            ]
        )
    out = pd.concat(sampled, ignore_index=True).drop_duplicates(subset=["pair_id"])
    out["human_review_label"] = ""
    return out


def source_shortcut_diagnostics(records: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (source, semantic), subset in records.groupby(["source_dataset", "semantic_class"], dropna=False):
        flags_expanded = subset["quality_flags"].map(parse_flags_json)
        rows.append(
            {
                "source_dataset": source,
                "semantic_class": semantic,
                "n_records": int(len(subset)),
                "subject_missing_rate": float(
                    flags_expanded.map(lambda f: "MISSING_SUBJECT" in f).mean()
                ),
                "sender_missing_rate": float(
                    flags_expanded.map(lambda f: "MISSING_SENDER" in f).mean()
                ),
                "receiver_missing_rate": float(
                    flags_expanded.map(lambda f: "MISSING_RECEIVER" in f).mean()
                ),
                "url_field_nonempty_rate": float(subset["urls_original"].map(lambda x: safe_text(x) != "").mean()),
                "html_present_rate": float(flags_expanded.map(lambda f: "HTML_PRESENT" in f).mean()),
                "subject_len_median": float(subset["subject_original"].map(lambda x: len(safe_text(x))).median()),
                "body_len_median": float(subset["body_original"].map(lambda x: len(safe_text(x))).median()),
                "unusual_spacing_rate": float(
                    flags_expanded.map(lambda f: "UNUSUAL_SPACING" in f).mean()
                ),
                "date_present_rate": float(subset["date_original"].map(lambda x: safe_text(x) != "").mean()),
            }
        )
    return pd.DataFrame(rows)


def balance_diagnostics(records: pd.DataFrame) -> dict[str, Any]:
    canonical = records[records["is_canonical"]]
    phishing = canonical[canonical["semantic_class"].isin(["phishing"])].shape[0]
    non_phishing = canonical[~canonical["semantic_class"].isin(["phishing"])].shape[0]
    legitimate = canonical[canonical["semantic_class"] == "legitimate"].shape[0]
    spam = canonical[canonical["semantic_class"] == "spam"].shape[0]
    negatives = canonical[canonical["source_dataset"].isin(["spamassassin", "ceas_08", "enron_csv", "ling"])]
    negative_source_counts = negatives["source_dataset"].value_counts().to_dict()
    largest_negative_source = max(negative_source_counts, key=negative_source_counts.get) if negative_source_counts else ""
    largest_negative_share = (
        negative_source_counts[largest_negative_source] / len(negatives) if len(negatives) else 0.0
    )
    nazario_pos = canonical[
        (canonical["source_dataset"] == "nazario") & (canonical["semantic_class"] == "phishing")
    ].shape[0]
    pf_clear = canonical[
        (canonical["source_dataset"] == "phishfuzzer_original_seed_v1")
        & (canonical["audit_category"] == "CLEAR_PHISHING")
    ].shape[0]
    return {
        "phishing_vs_non_phishing": {"phishing": int(phishing), "non_phishing": int(non_phishing)},
        "legitimate_vs_spam": {"legitimate": int(legitimate), "spam": int(spam)},
        "negative_source_composition": {str(k): int(v) for k, v in negative_source_counts.items()},
        "positive_provenance_composition": {
            "nazario": int(nazario_pos),
            "phishfuzzer_clear_phishing": int(pf_clear),
        },
        "largest_negative_source": largest_negative_source,
        "largest_negative_source_share": float(largest_negative_share),
    }


def provisional_pool_counts(records: pd.DataFrame) -> pd.DataFrame:
    canonical = records[records["is_canonical"]]

    def count_mask(mask: pd.Series) -> int:
        return int(mask.sum())

    pools = {
        "REAL_PHISHING_POOL": count_mask(
            (canonical["source_dataset"] == "nazario")
            & (canonical["semantic_class"] == "phishing")
            & (canonical["language"] == "en")
            & (canonical["eligibility_status"] == "ELIGIBLE")
        ),
        "SUPPLEMENTARY_PHISHING_POOL": count_mask(
            (canonical["source_dataset"] == "phishfuzzer_original_seed_v1")
            & (canonical["audit_category"] == "CLEAR_PHISHING")
            & (canonical["language"] == "en")
            & (canonical["provenance_type"] == "synthetic_or_curated")
            & (canonical["eligibility_status"] == "ELIGIBLE")
        ),
        "LEGITIMATE_POOL": count_mask(
            canonical["source_dataset"].isin(["spamassassin", "ceas_08", "enron_csv", "ling"])
            & (canonical["semantic_class"] == "legitimate")
            & (canonical["language"] == "en")
            & (canonical["eligibility_status"] == "ELIGIBLE")
        ),
        "SPAM_HARD_NEGATIVE_POOL": count_mask(
            canonical["source_dataset"].isin(["spamassassin", "ceas_08", "enron_csv", "ling"])
            & (canonical["semantic_class"] == "spam")
            & (canonical["language"] == "en")
            & (canonical["eligibility_status"] == "ELIGIBLE")
        ),
        "LIKELY_PHISHING_QUARANTINE": count_mask(
            (canonical["primary_disposition_reason"] == "LIKELY_PHISHING")
            | (canonical["audit_category"] == "LIKELY_PHISHING")
        ),
        "FRAUD_OOD_POOL": count_mask(canonical["eligibility_status"] == "HOLDOUT_OOD"),
        "AUXILIARY_VALIDATION": count_mask(canonical["eligibility_status"] == "AUXILIARY_ONLY"),
        "EXCLUDED": count_mask(canonical["eligibility_status"] == "EXCLUDED"),
        "REVIEW_REQUIRED": count_mask(canonical["eligibility_status"] == "REVIEW_REQUIRED"),
        "QUARANTINED": count_mask(canonical["eligibility_status"] == "QUARANTINED"),
    }
    return pd.DataFrame([{"pool_name": k, "provisional_count": v} for k, v in pools.items()])


def review_required_audit(records: pd.DataFrame) -> pd.DataFrame:
    review = records[records["eligibility_status"] == "REVIEW_REQUIRED"]
    if review.empty:
        return pd.DataFrame(columns=["primary_disposition_reason", "source_dataset", "count"])
    grouped = (
        review.groupby(["primary_disposition_reason", "source_dataset"])
        .size()
        .reset_index(name="count")
        .sort_values(["primary_disposition_reason", "source_dataset"])
    )
    return grouped


def exclusion_audit(records: pd.DataFrame) -> pd.DataFrame:
    excluded = records[records["eligibility_status"] == "EXCLUDED"]
    if excluded.empty:
        return pd.DataFrame(columns=["primary_disposition_reason", "source_dataset", "count"])
    return (
        excluded.groupby(["primary_disposition_reason", "source_dataset"])
        .size()
        .reset_index(name="count")
        .sort_values(["primary_disposition_reason", "source_dataset"])
    )


def positive_pool_breakdown(records: pd.DataFrame) -> dict[str, Any]:
    canonical = records[records["is_canonical"]]
    real = canonical[
        (canonical["source_dataset"] == "nazario")
        & (canonical["semantic_class"] == "phishing")
        & (canonical["language"] == "en")
        & (canonical["eligibility_status"] == "ELIGIBLE")
    ]
    supplementary = canonical[
        (canonical["source_dataset"] == "phishfuzzer_original_seed_v1")
        & (canonical["audit_category"] == "CLEAR_PHISHING")
        & (canonical["language"] == "en")
        & (canonical["eligibility_status"] == "ELIGIBLE")
    ]
    nazario_language_eligible = int(
        canonical[
            (canonical["source_dataset"] == "nazario")
            & ~canonical["primary_disposition_reason"].isin(
                ["CONFIRMED_NON_ENGLISH", "LANGUAGE_UNRESOLVED"]
            )
        ].shape[0]
    )
    return {
        "real_phishing_pool_total": int(len(real)),
        "real_phishing_by_evidence_source": real["language_evidence_source"].value_counts().astype(int).to_dict(),
        "supplementary_phishing_pool_total": int(len(supplementary)),
        "supplementary_by_audit_category": supplementary["audit_category"].value_counts().astype(int).to_dict(),
        "supplementary_by_evidence_source": supplementary["language_evidence_source"]
        .value_counts()
        .astype(int)
        .to_dict(),
        "nazario_language_eligible_total": nazario_language_eligible,
        "nazario_provisionally_positive_eligible": int(len(real)),
    }


def negative_pool_breakdown(records: pd.DataFrame) -> dict[str, Any]:
    canonical = records[records["is_canonical"]]
    negative_sources = ["spamassassin", "ceas_08", "enron_csv", "ling"]
    eligible_negatives = canonical[
        canonical["source_dataset"].isin(negative_sources)
        & (canonical["language"] == "en")
        & (canonical["eligibility_status"] == "ELIGIBLE")
    ]
    by_source = (
        eligible_negatives.groupby(["source_dataset", "semantic_class"]).size().unstack(fill_value=0).to_dict()
    )
    enron_spam_blocked = int(
        canonical[
            (canonical["source_dataset"] == "enron_csv")
            & (canonical["semantic_class"] == "spam")
            & (canonical["eligibility_status"] == "EXCLUDED")
        ].shape[0]
    )
    return {
        "eligible_negative_total": int(len(eligible_negatives)),
        "eligible_legitimate_total": int(
            eligible_negatives[eligible_negatives["semantic_class"] == "legitimate"].shape[0]
        ),
        "eligible_spam_hard_negative_total": int(
            eligible_negatives[eligible_negatives["semantic_class"] == "spam"].shape[0]
        ),
        "by_source_and_semantic_class": by_source,
        "enron_spam_blocked_total": enron_spam_blocked,
    }


def assess_notebook02_readiness(summary: dict[str, Any]) -> tuple[str, list[str]]:
    blockers: list[str] = []
    manifest_audit = summary.get("nazario_language_manifest_audit", {})
    if manifest_audit.get("unmatched_records", 1) != 0:
        blockers.append("Nazario language manifest join integrity failure")
    if summary.get("working_manifest_integrity", {}).get("row_count") != 87786:
        blockers.append("Working manifest row count does not reconcile with raw inputs")
    if summary.get("working_manifest_integrity", {}).get("unique_email_id") != 87786:
        blockers.append("Working manifest email_id values are not unique")

    leakage = summary.get("leakage_policy_integration", {})
    if not leakage:
        blockers.append("Validated EXP02/EXP03 leakage policy not integrated")
    else:
        if leakage.get("critical_chaining_blocker"):
            blockers.append(
                "Large leakage group with suspicious weak-edge transitive chaining"
            )
        invariants = leakage.get("invariants", {})
        if not invariants.get("invariants_passed"):
            blockers.append("Leakage integration invariants failed")
        if invariants.get("review_required_count", 1) != 0:
            blockers.append("Unresolved REVIEW_REQUIRED records remain after integration")

    documented_blockers = summary.get("leakage_documented_blockers", [])
    for item in documented_blockers:
        if "transitive chaining" in item.lower() and "requires methodological review" in item.lower():
            blockers.append(item)

    if blockers:
        return "NOTEBOOK02_INTEGRATION_COMPLETE_WITH_DOCUMENTED_BLOCKERS", blockers

    leakage_ready = leakage.get("notebook02_readiness_override")
    if leakage_ready:
        return leakage_ready, []

    return "NOTEBOOK02_READY_FOR_CORPUS_V1_DESIGN", []


def write_language_policy_integration_report(
    project_root: Path,
    records: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    report_path = project_root / "reports/email_preprocessing/language_policy_integration_summary.md"
    pools = summary["provisional_pool_counts"]
    pos = summary["positive_pool_breakdown"]
    neg = summary["negative_pool_breakdown"]
    review_df = pd.DataFrame(summary["review_required_breakdown"])
    exclusion_df = pd.DataFrame(summary["exclusion_breakdown"])
    readiness = summary["notebook02_readiness_status"]
    blockers = summary.get("notebook02_blockers", [])

    review_section = ""
    if not review_df.empty:
        for reason in sorted(review_df["primary_disposition_reason"].unique()):
            subset = review_df[review_df["primary_disposition_reason"] == reason]
            total = int(subset["count"].sum())
            sources = ", ".join(
                f"{row['source_dataset']} ({int(row['count'])})"
                for _, row in subset.iterrows()
            )
            review_section += f"- **{reason}:** {total} — {sources}\n"
    else:
        review_section = "- None\n"

    exclusion_section = ""
    if not exclusion_df.empty:
        for reason in sorted(exclusion_df["primary_disposition_reason"].unique())[:20]:
            subset = exclusion_df[exclusion_df["primary_disposition_reason"] == reason]
            total = int(subset["count"].sum())
            sources = ", ".join(
                f"{row['source_dataset']} ({int(row['count'])})"
                for _, row in subset.iterrows()
            )
            exclusion_section += f"- **{reason}:** {total} — {sources}\n"
    else:
        exclusion_section = "- None\n"

    pos_total = pools.get("REAL_PHISHING_POOL", 0) + pools.get("SUPPLEMENTARY_PHISHING_POOL", 0)
    neg_total = pools.get("LEGITIMATE_POOL", 0) + pools.get("SPAM_HARD_NEGATIVE_POOL", 0)
    ratio = round(pos_total / neg_total, 4) if neg_total else None

    content = f"""# Language Policy Integration Summary

**Project:** Adaptive Phishing Detection Framework  
**Pipeline stage:** Notebook 02 working preprocessing  
**Execution timestamp (UTC):** {summary["execution_timestamp_utc"]}  
**Language policy version:** {summary["language_policy_version"]}

## 1. Purpose

This report documents integration of approved language-evidence policies into Notebook 02.
The working manifest now reflects frozen experiment evidence and source-level documentation
decisions rather than provisional `LANGUAGE_UNKNOWN` review states.

## 2. Frozen evidence consumed

| Evidence artifact | SHA-256 | Rows |
|-------------------|---------|-----:|
| Nazario language manifest | `{summary["nazario_language_manifest_audit"]["manifest_sha256"]}` | {summary["nazario_language_manifest_audit"]["manifest_rows"]} |
| PhishFuzzer audit manifest | `{summary["phishfuzzer_audit_manifest_hash"]}` | 111 |

EXP01 policy references:

- Detector: `lingua-language-detector=={EXP01_DETECTOR_VERSION}`
- Preprocessing: `{EXP01_PREPROCESSING_VERSION}`
- Policy: `{EXP01_POLICY_VERSION}`

## 3. Source-level language policy

| Source | Language policy | Evidence source |
|--------|-----------------|-----------------|
| Nazario | Per-record EXP01 manifest | VALIDATED_LANGUAGE_DETECTOR / MANUAL_REVIEW |
| PhishFuzzer | Explicit `Language` metadata | EXPLICIT_RECORD_METADATA |
| SpamAssassin | Source-level English | SOURCE_LEVEL_DOCUMENTATION |
| CEAS-08 | Source-level English | SOURCE_LEVEL_DOCUMENTATION |
| Ling | Source-level English | SOURCE_LEVEL_DOCUMENTATION |
| Enron ham (`label=0`) | Source-level English | SOURCE_LEVEL_DOCUMENTATION |
| Enron spam (`label=1`) | `und` / not approved | UNKNOWN |
| Nigerian Fraud | Unchanged | UNKNOWN (HOLDOUT_OOD) |
| Phishing validation | Unchanged | UNKNOWN (AUXILIARY_ONLY) |

## 4. Nazario EXP01 integration

| Metric | Count |
|--------|------:|
| Raw Nazario records | {summary["nazario_language_manifest_audit"]["nazario_raw_records"]} |
| Manifest matched | {summary["nazario_language_manifest_audit"]["matched_records"]} |
| Manifest unmatched | {summary["nazario_language_manifest_audit"]["unmatched_records"]} |
| ENGLISH | {summary["nazario_language_manifest_audit"]["final_language_decision_counts"].get("ENGLISH", 0)} |
| NON_ENGLISH | {summary["nazario_language_manifest_audit"]["final_language_decision_counts"].get("NON_ENGLISH", 0)} |
| UNRESOLVED | {summary["nazario_language_manifest_audit"]["final_language_decision_counts"].get("UNRESOLVED", 0)} |
| Language-eligible Nazario | {pos["nazario_language_eligible_total"]} |
| Provisionally positive-eligible Nazario | {pos["nazario_provisionally_positive_eligible"]} |

## 5. Language evidence distribution

{pd.Series(summary["language_evidence_source_distribution"]).to_string()}

## 6. Provisional positive pools

| Pool | Count |
|------|------:|
| REAL_PHISHING_POOL | {pools.get("REAL_PHISHING_POOL", 0)} |
| SUPPLEMENTARY_PHISHING_POOL | {pools.get("SUPPLEMENTARY_PHISHING_POOL", 0)} |
| **Total provisional positives** | **{pos_total}** |

Nazario positive-eligible after all Notebook 02 rules: **{pos["nazario_provisionally_positive_eligible"]}** of 1,451 language-eligible Nazario records.

## 7. Provisional negative pools

| Component | Count |
|-----------|------:|
| Eligible legitimate total | {neg["eligible_legitimate_total"]} |
| Eligible spam hard-negative total | {neg["eligible_spam_hard_negative_total"]} |
| **Total eligible negatives** | **{neg_total}** |
| Enron spam blocked | {neg["enron_spam_blocked_total"]} |

## 8. Class distribution (provisional, unbalanced)

| Metric | Value |
|--------|------:|
| Provisional positives | {pos_total} |
| Provisional negatives | {neg_total} |
| Positive:negative ratio | {ratio if ratio is not None else "N/A"} |

No balancing, undersampling, oversampling, or SMOTE was applied.

## 9. REVIEW_REQUIRED audit

| Metric | Count |
|--------|------:|
| Previous REVIEW_REQUIRED | {summary["previous_review_required_count"]} |
| New REVIEW_REQUIRED | {pools.get("REVIEW_REQUIRED", 0)} |

Remaining reasons:

{review_section}

## 10. Exclusions

{exclusion_section}

## 11. Unresolved methodological blockers

- Final near-duplicate campaign threshold: **NOT_SELECTED**
- Final campaign grouping: **NOT_FROZEN**
- Email Corpus v1: **NOT_FROZEN**
- Positive-data sufficiency experiment: **NOT_RUN**

## 12. Readiness assessment

**Status:** `{readiness}`

"""
    if blockers:
        content += "Blockers:\n\n" + "\n".join(f"- {item}" for item in blockers) + "\n"
    else:
        content += (
            "Approved language policies are integrated; remaining statuses are documented. "
            "Corpus v1 design may proceed subject to separate authorization.\n"
        )

    report_path.write_text(content, encoding="utf-8")


def quality_flag_summary(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    exploded: list[dict[str, Any]] = []
    for _, row in records.iterrows():
        for flag in parse_flags_json(row["quality_flags"]):
            exploded.append({"quality_flag": flag, "source_dataset": row["source_dataset"]})
    flag_df = pd.DataFrame(exploded)
    if flag_df.empty:
        return pd.DataFrame(columns=["quality_flag", "count"]), pd.DataFrame(
            columns=["source_dataset", "quality_flag", "count"]
        )
    by_flag = flag_df.groupby("quality_flag").size().reset_index(name="count")
    by_source = flag_df.groupby(["source_dataset", "quality_flag"]).size().reset_index(name="count")
    return by_flag, by_source


def language_summary(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lang_counts = records.groupby(["language"]).size().reset_index(name="count")
    evidence_counts = records.groupby(["language_evidence_source"]).size().reset_index(name="count")
    und_by_source = (
        records[records["language"] == "und"].groupby("source_dataset").size().reset_index(name="count")
    )
    return lang_counts, evidence_counts, und_by_source


def cross_source_conflict_counts(cross_review_df: pd.DataFrame, duplicate_df: pd.DataFrame) -> dict[str, int]:
    conflicts = cross_review_df[cross_review_df["review_type"] == "CROSS_SOURCE_SEMANTIC_CONFLICT"]
    if conflicts.empty:
        return {
            "same_semantic_duplicates": int(
                duplicate_df[duplicate_df["relationship_type"].isin(["within_source_duplicate", "cross_source_duplicate"])].shape[0]
            ),
            "phishing_vs_legitimate_conflicts": 0,
            "phishing_vs_spam_conflicts": 0,
            "legitimate_vs_spam_conflicts": 0,
            "derived_copy_relationships": int(
                duplicate_df[duplicate_df["relationship_type"] == "derived_copy"].shape[0]
            ),
        }

    def pair_count(class_a: str, class_b: str) -> int:
        grouped = conflicts.groupby("group_id")
        total = 0
        for _, grp in grouped:
            classes = set(grp["semantic_class"].tolist())
            if frozenset({class_a, class_b}) <= classes:
                total += 1
        return total

    return {
        "same_semantic_duplicates": int(
            duplicate_df[duplicate_df["relationship_type"].isin(["within_source_duplicate", "cross_source_duplicate"])].shape[0]
        ),
        "phishing_vs_legitimate_conflicts": pair_count("phishing", "legitimate"),
        "phishing_vs_spam_conflicts": pair_count("phishing", "spam"),
        "legitimate_vs_spam_conflicts": pair_count("legitimate", "spam"),
        "derived_copy_relationships": int(
            duplicate_df[duplicate_df["relationship_type"] == "derived_copy"].shape[0]
        ),
    }


@dataclass
class PreprocessingOutputs:
    records: pd.DataFrame
    duplicate_groups: pd.DataFrame
    cross_source_review: pd.DataFrame
    near_duplicate_review_sample: pd.DataFrame
    within_near_pairs: pd.DataFrame
    cross_near_pairs: pd.DataFrame
    summary: dict[str, Any]


def run_preprocessing_pipeline(project_root: Path, *, write_outputs: bool = True) -> PreprocessingOutputs:
    source_validation = verify_raw_sources(project_root)
    if source_validation["status"] == "stop":
        raise PreprocessingStop(source_validation)

    audit_validation = validate_phishfuzzer_audit_manifest(project_root)
    if audit_validation["status"] == "stop":
        raise PreprocessingStop(audit_validation)

    frames = load_full_analysis_frames(project_root)
    nazario_manifest = load_nazario_language_manifest(project_root)
    records = build_canonical_records(frames, audit_validation["manifest"])
    records, nazario_manifest_audit = apply_nazario_language_manifest(records, nazario_manifest)
    records, artifact_matches = apply_nazario_artifact_rules(records)
    records, duplicate_groups, cross_source_review, duplicate_summary = analyze_duplicates(records)

    within_near_pairs = generate_near_duplicate_candidates(records, cross_source=False)
    cross_near_pairs = generate_near_duplicate_candidates(records, cross_source=True)
    near_duplicate_review_sample = sample_near_duplicate_review_pairs(within_near_pairs, cross_near_pairs)

    if not cross_near_pairs.empty:
        cross_near_review = pd.DataFrame(
            {
                "review_id": cross_near_pairs["pair_id"],
                "review_type": "CROSS_SOURCE_NEAR_DUP_REVIEW",
                "group_id": cross_near_pairs["pair_id"],
                "normalized_content_hash": "",
                "email_id": cross_near_pairs["email_id_a"],
                "source_dataset": cross_near_pairs["source_dataset_a"],
                "semantic_class": cross_near_pairs["semantic_class_a"],
                "source_original_label": "",
                "subject_preview": cross_near_pairs["subject_preview_a"],
                "body_preview": cross_near_pairs["body_preview_a"],
                "disposition": "REVIEW_ONLY",
                "notes": cross_near_pairs.apply(
                    lambda r: (
                        f"Cross-source near-dup candidate vs {r['email_id_b']} "
                        f"(jaccard={r['jaccard_similarity']})"
                    ),
                    axis=1,
                ),
                "paired_email_id": cross_near_pairs["email_id_b"],
                "jaccard_similarity": cross_near_pairs["jaccard_similarity"],
            }
        )
        if cross_source_review.empty:
            cross_source_review = cross_near_review
        else:
            cross_source_review = pd.concat([cross_source_review, cross_near_review], ignore_index=True, sort=False)

    quality_by_flag, quality_by_source = quality_flag_summary(records)
    lang_counts, evidence_counts, und_by_source = language_summary(records)
    shortcut_df = source_shortcut_diagnostics(records)
    balance = balance_diagnostics(records)
    pools_df = provisional_pool_counts(records)
    conflict_counts = cross_source_conflict_counts(cross_source_review, duplicate_groups)
    review_required_df = review_required_audit(records)
    exclusion_df = exclusion_audit(records)
    positive_breakdown = positive_pool_breakdown(records)
    positive_breakdown["nazario_language_eligible_total"] = int(
        nazario_manifest_audit["final_language_decision_counts"].get("ENGLISH", 0)
    )
    negative_breakdown = negative_pool_breakdown(records)
    language_evidence_distribution = (
        records.groupby("language_evidence_source").size().astype(int).to_dict()
    )

    manifest_path = project_root / "datasets/processed/emails/email_record_manifest_v1_working.csv"
    working_manifest_integrity = {
        "path": "datasets/processed/emails/email_record_manifest_v1_working.csv",
        "row_count": int(len(records)),
        "unique_email_id": int(records["email_id"].nunique()),
        "unique_source_record_id": int(records["source_record_id"].nunique()),
    }

    execution_ts = datetime.now(timezone.utc).isoformat()
    summary = {
        "pipeline_stage": "email_preprocessing_working_v1",
        "execution_timestamp_utc": execution_ts,
        "raw_source_hashes": {k: v["sha256"] for k, v in source_validation["sources"].items()},
        "phishfuzzer_audit_manifest_hash": audit_validation["file_sha256"],
        "phishfuzzer_audit_manifest_path": "datasets/processed/emails/email_phishfuzzer_audit_manifest_v1.csv",
        "nazario_language_manifest_path": NAZARIO_LANGUAGE_MANIFEST_REL,
        "nazario_language_manifest_sha256": NAZARIO_LANGUAGE_MANIFEST_SHA256,
        "exp01_policy_version": EXP01_POLICY_VERSION,
        "exp01_preprocessing_version": EXP01_PREPROCESSING_VERSION,
        "exp01_detector_version": EXP01_DETECTOR_VERSION,
        "audit_version": audit_validation["audit_version"],
        "duplicate_normalization_version": EMAIL_DUP_NORM_VERSION,
        "quality_rule_version": QUALITY_RULE_VERSION,
        "language_policy_version": LANGUAGE_POLICY_VERSION,
        "canonicalization_rule_version": CANONICALIZATION_RULE_VERSION,
        "near_duplicate_candidate_generation_version": NEAR_DUP_CANDIDATE_VERSION,
        "near_duplicate_candidate_min_jaccard": NEAR_DUP_CANDIDATE_MIN_JACCARD,
        "random_seed": RANDOM_SEED,
        "previous_review_required_count": PREVIOUS_REVIEW_REQUIRED_COUNT,
        "source_validation": source_validation,
        "audit_validation": {
            k: audit_validation[k]
            for k in audit_validation
            if k not in {"manifest", "hash_rows"}
        },
        "nazario_language_manifest_audit": nazario_manifest_audit,
        "record_counts_by_source": records.groupby("source_dataset").size().to_dict(),
        "semantic_counts_by_source": (
            records.groupby(["source_dataset", "semantic_class"]).size().unstack(fill_value=0).to_dict()
        ),
        "language_evidence_source_distribution": language_evidence_distribution,
        "duplicate_summary": duplicate_summary,
        "cross_source_conflict_counts": conflict_counts,
        "within_near_duplicate_distribution": similarity_distribution_summary(within_near_pairs),
        "cross_near_duplicate_distribution": similarity_distribution_summary(cross_near_pairs),
        "near_duplicate_review_sample": {
            "n_pairs": int(len(near_duplicate_review_sample)),
            "seed": RANDOM_SEED,
            "output_path": "datasets/processed/emails/email_near_duplicate_review_sample_v1.csv",
        },
        "balance_diagnostics": balance,
        "provisional_pool_counts": pools_df.set_index("pool_name")["provisional_count"].to_dict(),
        "positive_pool_breakdown": positive_breakdown,
        "negative_pool_breakdown": negative_breakdown,
        "review_required_breakdown": review_required_df.to_dict(orient="records"),
        "exclusion_breakdown": exclusion_df.to_dict(orient="records"),
        "nazario_artifact_candidates": artifact_matches.to_dict(orient="records"),
        "working_manifest_integrity": working_manifest_integrity,
        "stop_condition": {
            "deterministic_preprocessing_stages": "COMPLETE",
            "near_duplicate_candidates": "GENERATED",
            "human_review_sample": "GENERATED",
            "language_policy_integration": "COMPLETE",
            "exp02_positive_leakage_policy": "INTEGRATED",
            "exp03_negative_leakage_policy": "INTEGRATED",
            "leakage_group_assignment": "COMPLETE",
            "final_campaign_threshold": "NOT_APPLICABLE_USE_LEAKAGE_POLICY",
            "final_campaign_grouping": "NOT_FROZEN",
            "email_corpus_candidate_v1": "NOT_FROZEN",
            "status": "LEAKAGE_POLICY_INTEGRATED",
        },
    }
    from email_pipeline.leakage_policy_integration import (  # noqa: PLC0415
        LeakageIntegrationError,
        integrate_leakage_policies,
    )

    try:
        records, leakage_summary = integrate_leakage_policies(
            records, project_root, write_outputs=write_outputs
        )
    except LeakageIntegrationError as exc:
        raise PreprocessingStop({"status": "stop", "errors": [str(exc)]}) from exc

    summary["leakage_policy_integration"] = leakage_summary
    summary["leakage_documented_blockers"] = []
    if leakage_summary.get("ham_spam_semantic_conflict_pairs_at_threshold", 0) > 0:
        summary["leakage_documented_blockers"].append(
            "HAM/SPAM semantic conflicts documented at negative threshold; labels preserved"
        )
    if not leakage_summary.get("critical_chaining_blocker"):
        leakage_summary["notebook02_readiness_override"] = "NOTEBOOK02_READY_FOR_CORPUS_V1_DESIGN"

    working_manifest_integrity["row_count"] = int(len(records))
    working_manifest_integrity["unique_email_id"] = int(records["email_id"].nunique())
    working_manifest_integrity["unique_source_record_id"] = int(records["source_record_id"].nunique())
    summary["working_manifest_integrity"] = working_manifest_integrity

    readiness_status, readiness_blockers = assess_notebook02_readiness(summary)
    summary["notebook02_readiness_status"] = readiness_status
    summary["notebook02_blockers"] = readiness_blockers

    if write_outputs:
        processed_dir = project_root / "datasets/processed/emails"
        reports_dir = project_root / "reports/email_preprocessing"
        processed_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        records.to_csv(manifest_path, index=False)
        working_manifest_integrity["sha256"] = sha256_file(manifest_path)
        summary["working_manifest_integrity"] = working_manifest_integrity

        duplicate_groups.to_csv(processed_dir / "email_duplicate_groups_v1_working.csv", index=False)
        cross_source_review.to_csv(processed_dir / "email_cross_source_review_v1.csv", index=False)
        near_duplicate_review_sample.to_csv(
            processed_dir / "email_near_duplicate_review_sample_v1.csv", index=False
        )

        quality_by_flag.to_csv(reports_dir / "quality_flag_summary.csv", index=False)
        quality_by_source.to_csv(reports_dir / "quality_flag_by_source.csv", index=False)
        lang_counts.to_csv(reports_dir / "language_evidence_summary.csv", index=False)
        evidence_counts.to_csv(reports_dir / "language_evidence_source_summary.csv", index=False)
        und_by_source.to_csv(reports_dir / "language_und_by_source.csv", index=False)
        pd.DataFrame([duplicate_summary]).to_csv(reports_dir / "duplicate_summary.csv", index=False)
        shortcut_df.to_csv(reports_dir / "source_shortcut_diagnostics.csv", index=False)
        pd.DataFrame([balance]).to_csv(reports_dir / "balance_diagnostics.csv", index=False)
        pools_df.to_csv(reports_dir / "pool_composition_working.csv", index=False)
        review_required_df.to_csv(reports_dir / "review_required_breakdown.csv", index=False)
        exclusion_df.to_csv(reports_dir / "exclusion_breakdown.csv", index=False)

        with (reports_dir / "preprocessing_working_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=True, default=str)

        write_language_policy_integration_report(project_root, records, summary)

    return PreprocessingOutputs(
        records=records,
        duplicate_groups=duplicate_groups,
        cross_source_review=cross_source_review,
        near_duplicate_review_sample=near_duplicate_review_sample,
        within_near_pairs=within_near_pairs,
        cross_near_pairs=cross_near_pairs,
        summary=summary,
    )
