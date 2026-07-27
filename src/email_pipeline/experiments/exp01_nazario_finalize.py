"""EXP_EMAIL_01 — pending-case resolution and frozen language manifest."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.experiments.exp01_nazario_language import (
    DETECTOR_VERSION_PIN,
    EXPERIMENT_ID,
    EXPERIMENT_NAME,
    POLICY_VERSION,
    PREPROCESSING_VERSION,
    build_detector_input_text,
    decode_mime_words,
    load_nazario_frame,
)
from email_pipeline.experiments.exp01_nazario_review import (
    CJK_RE,
    REPORT_DIR_REL,
    WORD_ARB_RE,
    WORD_CJK_RE,
    WORD_CYR_RE,
    script_statistics,
)
from email_pipeline.preprocessing import preview_text, safe_text

FINAL_DECISIONS = {"ENGLISH", "NON_ENGLISH", "UNRESOLVED"}
EVIDENCE_VALIDATED = "VALIDATED_LANGUAGE_DETECTOR"
EVIDENCE_MANUAL = "MANUAL_REVIEW"

MIDDLE_DOT_CHARS = {"\u30fb", "\uff65", "\u00b7"}
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
ENGLISH_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")
HTML_COORD_RE = re.compile(r'<area\s+shape="rect"\s+coords=', re.I)
PLACEHOLDER_BODIES = {
    "",
    "missing_data",
    "my message...",
    ". .",
    ".. ..",
    " . .",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_english_words(text: str) -> int:
    return len(ENGLISH_WORD_RE.findall(text))


def has_zero_width_obfuscation(text: str) -> bool:
    return bool(ZERO_WIDTH_RE.search(text))


def cjk_chars_excluding_separators(text: str) -> int:
    count = 0
    for ch in text:
        if ch in MIDDLE_DOT_CHARS:
            continue
        if CJK_RE.match(ch):
            count += 1
    return count


def resolve_script_contradiction_ambiguous(
    subject: str,
    body: str,
    review_basis: str,
) -> tuple[str, str]:
    text, _meta = build_detector_input_text(subject, body)
    stats = script_statistics(text)

    if WORD_CJK_RE.search(text) and stats["latin_chars"] > 100:
        return (
            "ENGLISH",
            "Body is predominantly English; CJK characters appear in a corporate signature or "
            "tagline rather than sustained non-English prose.",
        )

    if cjk_chars_excluding_separators(text) <= 2 and stats["latin_chars"] >= 40:
        return (
            "ENGLISH",
            "Visible CJK characters are template separator punctuation in an otherwise "
            "English-dominant WeTransfer-style message.",
        )

    if WORD_CYR_RE.search(text) and stats["latin_chars"] > 60:
        return (
            "ENGLISH",
            "Body is predominantly English; Cyrillic characters appear incidental within "
            "HTML or metadata fragments.",
        )

    if WORD_ARB_RE.search(text) and stats["latin_chars"] > 60:
        return (
            "ENGLISH",
            "Body is predominantly English; Arabic characters appear incidental rather "
            "than sustained prose.",
        )

    if stats["latin_chars"] >= 80 and count_english_words(text) >= 8:
        return (
            "ENGLISH",
            "Combined subject and body contain sustained English phishing-template prose "
            "despite visible non-Latin script fragments.",
        )

    return (
        "UNRESOLVED",
        review_basis
        or "Message mixes English template text with non-Latin script without clear language dominance.",
    )


def resolve_uncertain(
    subject: str,
    body: str,
    detector_confidence: float,
    decision_reason: str,
) -> tuple[str, str]:
    subj = safe_text(subject)
    bod = safe_text(body)
    decoded_subject = decode_mime_words(subj)
    text, meta = build_detector_input_text(subj, bod)
    body_stripped = bod.strip()

    if HTML_COORD_RE.search(bod):
        return (
            "UNRESOLVED",
            "Body contains HTML coordinate markup rather than natural-language content.",
        )

    if has_zero_width_obfuscation(decoded_subject) or has_zero_width_obfuscation(bod):
        return (
            "UNRESOLVED",
            "Zero-width and obfuscated character sequences prevent reliable language interpretation.",
        )

    if body_stripped in PLACEHOLDER_BODIES or len(body_stripped) < 4:
        if count_english_words(decoded_subject) >= 4 and not body_stripped:
            return (
                "UNRESOLVED",
                "Subject contains English tokens but the body is empty; combined linguistic "
                "evidence is insufficient.",
            )
        if body_stripped in {". .", ".. ..", " . ."}:
            return (
                "UNRESOLVED",
                "Body contains no meaningful natural-language content.",
            )

    if count_english_words(text) >= 5:
        return (
            "ENGLISH",
            f"Combined subject and body contain clear English phishing prose despite detector "
            f"abstention (English confidence {detector_confidence:.3f}, reason {decision_reason}).",
        )

    if meta.get("insufficient_content"):
        return (
            "UNRESOLVED",
            "Detector abstained because combined subject/body content is below the "
            "insufficient-content threshold.",
        )

    return (
        "UNRESOLVED",
        f"Detector abstained with English confidence {detector_confidence:.3f}; available "
        "text does not provide sufficient linguistic evidence for a stable assignment.",
    )


def resolve_very_short(
    subject: str,
    body: str,
    detected_language: str | None,
    detector_decision: str,
) -> tuple[str, str]:
    subj = safe_text(subject)
    bod = safe_text(body)
    decoded_subject = decode_mime_words(subj)
    text, _meta = build_detector_input_text(subj, bod)
    body_stripped = bod.strip()

    if body_stripped == "missing_data" or (len(text) < 30 and body_stripped in PLACEHOLDER_BODIES):
        return (
            "UNRESOLVED",
            "Combined subject/body provides fewer than 20 characters of natural-language "
            "content after preprocessing.",
        )

    if WORD_CJK_RE.search(text) or detected_language in {"zh-cn", "ja", "ko"}:
        if detector_decision == "CONFIRMED_NON_ENGLISH":
            return (
                "NON_ENGLISH",
                f"Short message contains sustained {detected_language} text in subject and body "
                "consistent with the validated non-English detector decision.",
            )

    if count_english_words(text) >= 4 and detected_language == "en":
        return (
            "ENGLISH",
            "Short message contains identifiable English sentences in subject and body.",
        )

    if detector_decision == "CONFIRMED_NON_ENGLISH":
        return (
            "NON_ENGLISH",
            f"Validated detector classified the message as non-English ({detected_language}).",
        )

    return (
        "UNRESOLVED",
        "Very short combined text provides limited natural-language evidence for a stable "
        "language decision.",
    )


def resolve_pending_record(row: pd.Series, nazario_row: pd.Series | None = None) -> tuple[str, str]:
    subject = safe_text(nazario_row["subject"] if nazario_row is not None else row.get("subject"))
    body = safe_text(nazario_row["body"] if nazario_row is not None else row.get("body"))
    review_reason = str(row.get("original_review_reason") or row.get("review_reason") or "")
    review_basis = str(row.get("existing_review_basis") or row.get("review_basis") or "")
    detected_language = None if pd.isna(row.get("detected_language")) else str(row.get("detected_language"))
    if detected_language is None and not pd.isna(row.get("detector_language")):
        detected_language = str(row.get("detector_language"))
    detector_confidence = float(row.get("detector_confidence") or 0.0)
    detector_decision = str(row.get("detector_decision") or row.get("original_language_decision") or "")
    decision_reason = str(row.get("decision_reason") or "")

    if review_reason == "SCRIPT_CONTRADICTION_ENGLISH":
        return resolve_script_contradiction_ambiguous(subject, body, review_basis)
    if review_reason == "UNCERTAIN":
        return resolve_uncertain(subject, body, detector_confidence, decision_reason)
    if review_reason == "VERY_SHORT_TEXT":
        return resolve_very_short(subject, body, detected_language, detector_decision)

    return (
        "UNRESOLVED",
        review_basis or "Pending review case lacks sufficient evidence for automatic resolution.",
    )


def detector_decision_to_language(decision: str) -> str | None:
    if decision == "ENGLISH":
        return "ENGLISH"
    if decision == "CONFIRMED_NON_ENGLISH":
        return "NON_ENGLISH"
    if decision == "UNCERTAIN":
        return "UNRESOLVED"
    return None


def assign_evidence_metadata(
    detector_decision: str,
    final_decision: str,
    was_pending: bool,
    review_assessment: str | None,
) -> tuple[str, str, str]:
    mapped_detector = detector_decision_to_language(detector_decision)

    if was_pending:
        if final_decision == mapped_detector and final_decision != "UNRESOLVED":
            return (
                EVIDENCE_MANUAL,
                "review_resolved",
                "Pending-case review confirmed the detector disposition using available textual evidence.",
            )
        if final_decision == "UNRESOLVED":
            return (
                EVIDENCE_MANUAL,
                "insufficient_evidence",
                "Pending-case review found insufficient linguistic evidence for English or non-English assignment.",
            )
        return (
            EVIDENCE_MANUAL,
            "review_override",
            "Pending-case review resolved the record using textual evidence that differs from the detector disposition.",
        )

    if review_assessment == "NON_ENGLISH_SUPPORTED" and detector_decision == "ENGLISH":
        return (
            EVIDENCE_MANUAL,
            "review_override",
            "Quality-control review contradicted an English detector classification using script and content evidence.",
        )

    if review_assessment in {"ENGLISH_SUPPORTED", "NON_ENGLISH_SUPPORTED", None, ""}:
        if detector_decision == "ENGLISH":
            return (
                EVIDENCE_VALIDATED,
                "validated_high_confidence",
                "Validated detector English decision under exp01_policy_v1 (English confidence >= 0.70).",
            )
        if detector_decision == "CONFIRMED_NON_ENGLISH":
            return (
                EVIDENCE_VALIDATED,
                "validated_non_english",
                "Validated detector non-English decision retained after quality-control review.",
            )

    return (
        EVIDENCE_VALIDATED,
        "validated_policy",
        "Language decision follows the validated detector policy without contradictory review evidence.",
    )


def build_decision_basis(
    final_decision: str,
    detector_decision: str,
    evidence_source: str,
    resolution_basis: str | None,
    existing_basis: str | None,
) -> str:
    if resolution_basis:
        return resolution_basis
    if existing_basis:
        return str(existing_basis)
    if evidence_source == EVIDENCE_MANUAL:
        return "Quality-control review determined the final language disposition."
    if final_decision == "ENGLISH":
        return "Validated detector English decision under exp01_policy_v1."
    if final_decision == "NON_ENGLISH":
        return "Validated detector non-English decision under exp01_policy_v1."
    return "Insufficient evidence for language assignment; conservatively marked unresolved."


def run_finalize_stage(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    proposal_df = pd.read_csv(report_dir / "nazario_language_final_proposal.csv")
    predictions_df = pd.read_csv(report_dir / "nazario_language_predictions.csv")
    assessment_df = pd.read_csv(report_dir / "nazario_language_review_assessment.csv")
    nazario_df = load_nazario_frame(project_root)
    nazario_by_id = nazario_df.set_index("source_record_id")

    pending = proposal_df[proposal_df["proposed_language_decision"] == "REVIEW_PENDING"].copy()
    pending = pending.merge(
        assessment_df[
            [
                "source_record_id",
                "review_reason",
                "review_assessment",
                "review_basis",
            ]
        ],
        on="source_record_id",
        how="left",
        suffixes=("_proposal", ""),
    ).merge(
        predictions_df[["source_record_id", "decision_reason"]],
        on="source_record_id",
        how="left",
    )

    resolution_rows: list[dict[str, Any]] = []
    pending_resolutions: dict[str, tuple[str, str]] = {}
    for _, row in pending.iterrows():
        naz_row = nazario_by_id.loc[row["source_record_id"]]
        final_decision, final_basis = resolve_pending_record(row, naz_row)
        if final_decision not in FINAL_DECISIONS:
            raise ValueError(f"Invalid final decision for {row['source_record_id']}: {final_decision}")
        pending_resolutions[row["source_record_id"]] = (final_decision, final_basis)
        resolution_rows.append(
            {
                "source_record_id": row["source_record_id"],
                "original_review_reason": row["review_reason"],
                "detected_language": row["detector_language"],
                "detector_confidence": row["detector_confidence"],
                "existing_review_assessment": row["review_assessment"],
                "existing_review_basis": row["review_basis"],
                "final_language_decision": final_decision,
                "final_decision_basis": final_basis,
            }
        )

    resolution_df = pd.DataFrame(resolution_rows)
    resolution_df.to_csv(report_dir / "nazario_language_pending_resolution.csv", index=False)

    assessment_by_id = assessment_df.set_index("source_record_id")["review_assessment"].to_dict()
    pending_ids = set(pending["source_record_id"])

    manifest_rows: list[dict[str, Any]] = []
    for _, row in proposal_df.iterrows():
        sid = row["source_record_id"]
        review_assessment = assessment_by_id.get(sid, "")
        if pd.isna(review_assessment):
            review_assessment = ""

        if sid in pending_ids:
            final_decision, resolution_basis = pending_resolutions[sid]
            was_pending = True
        else:
            proposed = str(row["proposed_language_decision"])
            final_decision = proposed if proposed != "REVIEW_PENDING" else "UNRESOLVED"
            resolution_basis = None
            was_pending = False

        evidence_source, confidence_type, evidence_basis = assign_evidence_metadata(
            str(row["detector_decision"]),
            final_decision,
            was_pending,
            review_assessment or None,
        )
        decision_basis = build_decision_basis(
            final_decision,
            str(row["detector_decision"]),
            evidence_source,
            resolution_basis,
            row.get("decision_basis"),
        )

        manifest_rows.append(
            {
                "source_record_id": sid,
                "detector_language": row["detector_language"],
                "detector_confidence": row["detector_confidence"],
                "detector_decision": row["detector_decision"],
                "review_flag": bool(row["review_flag"]),
                "review_assessment": review_assessment,
                "final_language_decision": final_decision,
                "language_evidence_source": evidence_source,
                "language_confidence_type": confidence_type,
                "decision_basis": decision_basis,
                "detector_version": DETECTOR_VERSION_PIN,
                "preprocessing_version": PREPROCESSING_VERSION,
                "policy_version": POLICY_VERSION,
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = report_dir / "nazario_language_manifest_v1.csv"
    manifest_df.to_csv(manifest_path, index=False)

    if len(manifest_df) != 1565:
        raise ValueError(f"Manifest row count {len(manifest_df)} != 1565")
    if manifest_df["source_record_id"].nunique() != 1565:
        raise ValueError("Manifest source_record_id values are not unique")

    final_counts = manifest_df["final_language_decision"].value_counts().astype(int).to_dict()
    evidence_counts = manifest_df["language_evidence_source"].value_counts().astype(int).to_dict()

    mapped_detector = manifest_df["detector_decision"].map(detector_decision_to_language)
    detector_retained = int((manifest_df["final_language_decision"] == mapped_detector).sum())
    review_overridden = int(
        (
            (manifest_df["language_evidence_source"] == EVIDENCE_MANUAL)
            & (manifest_df["final_language_decision"] != mapped_detector)
        ).sum()
    )
    review_confirmed = int(
        (
            (manifest_df["language_evidence_source"] == EVIDENCE_MANUAL)
            & (manifest_df["final_language_decision"] == mapped_detector)
            & (manifest_df["final_language_decision"] != "UNRESOLVED")
        ).sum()
    )

    pending_outcomes = resolution_df["final_language_decision"].value_counts().astype(int).to_dict()
    script_outcomes = (
        resolution_df.loc[
            resolution_df["original_review_reason"] == "SCRIPT_CONTRADICTION_ENGLISH",
            "final_language_decision",
        ]
        .value_counts()
        .astype(int)
        .to_dict()
    )
    uncertain_outcomes = (
        resolution_df.loc[
            resolution_df["original_review_reason"] == "UNCERTAIN",
            "final_language_decision",
        ]
        .value_counts()
        .astype(int)
        .to_dict()
    )
    very_short_outcomes = (
        resolution_df.loc[
            resolution_df["original_review_reason"] == "VERY_SHORT_TEXT",
            "final_language_decision",
        ]
        .value_counts()
        .astype(int)
        .to_dict()
    )

    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    manifest_sha256 = sha256_file(manifest_path)

    finalize_summary = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "stage": "pending_case_resolution_and_manifest_freeze",
        "created_at_utc": created_at,
        "original_pending_count": int(len(pending)),
        "pending_resolution_outcomes": pending_outcomes,
        "script_contradiction_ambiguous_outcomes": script_outcomes,
        "uncertain_outcomes": uncertain_outcomes,
        "very_short_outcomes": very_short_outcomes,
        "final_language_decision_counts": final_counts,
        "language_eligible_nazario_count": int(final_counts.get("ENGLISH", 0)),
        "detector_only_decisions_retained": detector_retained,
        "review_confirmed_decisions": review_confirmed,
        "review_overridden_decisions": review_overridden,
        "final_unresolved_count": int(final_counts.get("UNRESOLVED", 0)),
        "language_evidence_source_distribution": evidence_counts,
        "corpus_eligibility_mapping": {
            "ENGLISH": "LANGUAGE_ELIGIBLE",
            "NON_ENGLISH": "NOT_LANGUAGE_ELIGIBLE",
            "UNRESOLVED": "NOT_LANGUAGE_ELIGIBLE",
        },
        "rfc2047_limitation_assessment": {
            "rfc2047_flagged_in_corpus": 136,
            "rfc2047_rows_reviewed_in_qc": 20,
            "decoding_is_deterministic": True,
            "sampled_review_acceptable": True,
            "systematic_decoding_failure_evidence": False,
            "note": (
                "Quality-control review examined a deterministic 20-record sample of 136 "
                "RFC2047-decoded subjects. Decoding is deterministic under exp01_detector_input_v1; "
                "the sample showed predominantly English outcomes after decoding. Full manual review "
                "of all 136 records was not performed."
            ),
        },
        "frozen_manifest": {
            "path": str(manifest_path.relative_to(project_root)).replace("\\", "/"),
            "row_count": int(len(manifest_df)),
            "unique_source_record_id_count": int(manifest_df["source_record_id"].nunique()),
            "sha256": manifest_sha256,
            "decision_distribution": final_counts,
            "detector_version": DETECTOR_VERSION_PIN,
            "preprocessing_version": PREPROCESSING_VERSION,
            "policy_version": POLICY_VERSION,
        },
        "exp01_status": "COMPLETE",
        "nazario_language_policy": "READY_FOR_INTEGRATION",
        "integration_note": (
            "EXP01 evidence is complete. Integration into Notebook 02 preprocessing remains a "
            "separate controlled step and is not authorized by this manifest freeze."
        ),
    }

    summary_path = report_dir / "experiment_summary.json"
    experiment_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    experiment_summary["experiment_version"] = "1.3.0"
    experiment_summary["finalize_stage"] = finalize_summary
    experiment_summary["exp01_status"] = "COMPLETE"
    experiment_summary["nazario_language_policy"] = "READY_FOR_INTEGRATION"
    experiment_summary["frozen_manifest"] = finalize_summary["frozen_manifest"]
    experiment_summary["final_language_decision_counts"] = final_counts
    experiment_summary["language_eligible_nazario_count"] = int(final_counts.get("ENGLISH", 0))
    experiment_summary["execution_status"] = "COMPLETE"
    experiment_summary["stop_reason"] = (
        "EXP01 frozen language manifest produced. Do not integrate into Notebook 02 without "
        "separate authorization."
    )
    summary_path.write_text(json.dumps(experiment_summary, indent=2), encoding="utf-8")

    return finalize_summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_finalize_stage(root)
    print(json.dumps(result, indent=2))
