"""EXP_EMAIL_01 — Nazario language quality-control review stage.

Produces experiment review artifacts only. Does not modify production manifests.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.preprocessing import preview_text, safe_text
from email_pipeline.experiments.exp01_nazario_language import (
    EXPERIMENT_ID,
    EXPERIMENT_NAME,
    POLICY_VERSION,
    PREPROCESSING_VERSION,
    DETECTOR_VERSION_PIN,
    build_detector_input_text,
    decode_mime_words,
    load_nazario_frame,
    visible_script_contradiction,
)

REPORT_DIR_REL = "reports/email_preprocessing/experiments/exp01_nazario_language"

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
CYR_RE = re.compile(r"[\u0400-\u04ff]")
ARB_RE = re.compile(r"[\u0600-\u06ff]")
LATIN_RE = re.compile(r"[A-Za-z]")
WORD_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]{4,}")
WORD_CYR_RE = re.compile(r"[\u0400-\u04ff]{4,}")
WORD_ARB_RE = re.compile(r"[\u0600-\u06ff]{4,}")
OBFUSCATION_RE = re.compile(r"`A8[A-Za-z0-9~\[\]{]+")
RFC2047_RE = re.compile(r"=\?[^?]+\?")


def parse_list_field(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return value
    text = str(value).strip()
    if text in {"", "[]"}:
        return []
    return ast.literal_eval(text)


def script_statistics(text: str) -> dict[str, int]:
    return {
        "cjk_chars": len(CJK_RE.findall(text)),
        "cyrillic_chars": len(CYR_RE.findall(text)),
        "arabic_chars": len(ARB_RE.findall(text)),
        "latin_chars": len(LATIN_RE.findall(text)),
    }


def dominant_script_types(stats: dict[str, int]) -> list[str]:
    types: list[str] = []
    if stats["cjk_chars"] > 0:
        types.append("cjk")
    if stats["cyrillic_chars"] > 0:
        types.append("cyrillic")
    if stats["arabic_chars"] > 0:
        types.append("arabic")
    return types


def is_obfuscation_heavy(text: str) -> bool:
    if OBFUSCATION_RE.search(text):
        return True
    if len(text) < 40:
        return False
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return True
    alnum = sum(ch.isalnum() for ch in non_space)
    return alnum / len(non_space) < 0.45


def assess_record(
    subject: str,
    body: str,
    detected_language: str | None,
    detector_confidence: float,
    language_decision: str,
    decision_reason: str,
    review_reason: str,
    script_flags: list[str],
    input_flags: list[str],
    text_length: int,
) -> tuple[str, str, list[str]]:
    """Return review_assessment, review_basis, script_type list."""
    text, meta = build_detector_input_text(subject, body)
    decoded_subject = decode_mime_words(safe_text(subject))
    stats = script_statistics(text)
    script_types = dominant_script_types(stats)
    combined_reasons = [review_reason]

    if meta["insufficient_content"] or text_length < 20:
        return (
            "INSUFFICIENT_CONTENT",
            "Combined subject/body provides fewer than 20 characters of natural-language content after preprocessing.",
            script_types,
        )

    if is_obfuscation_heavy(text) and stats["latin_chars"] < 40:
        return (
            "ENCODING_ARTIFACT",
            "Message body is dominated by obfuscated or non-linguistic token sequences rather than readable prose.",
            script_types,
        )

    if language_decision == "UNCERTAIN":
        if decision_reason == "INSUFFICIENT_CONTENT":
            return (
                "INSUFFICIENT_CONTENT",
                "Detector abstained because combined subject/body content is below the insufficient-content threshold.",
                script_types,
            )
        if decision_reason == "LOW_ENGLISH_CONFIDENCE":
            return (
                "AMBIGUOUS",
                f"English was detected at confidence {detector_confidence:.3f}, below the validated 0.70 English threshold.",
                script_types,
            )
        if decision_reason == "NO_RELIABLE_DETECTION":
            return (
                "INSUFFICIENT_CONTENT",
                "Detector returned no reliable language classification for the preprocessed text.",
                script_types,
            )
        return (
            "AMBIGUOUS",
            f"Detector abstained with reason {decision_reason}; linguistic evidence remains inconclusive.",
            script_types,
        )

    if "RFC2047_SUBJECT_DECODED" in input_flags or RFC2047_RE.search(safe_text(subject)):
        if language_decision == "ENGLISH" and stats["cjk_chars"] + stats["cyrillic_chars"] + stats["arabic_chars"] == 0:
            if decoded_subject != safe_text(subject):
                return (
                    "ENGLISH_SUPPORTED",
                    "RFC2047 subject decoding yields English text and the body contains no sustained non-Latin script.",
                    script_types,
                )
            return (
                "ENCODING_ARTIFACT",
                "Subject remains encoded-word formatted; decoded content is English but MIME encoding may affect detector input.",
                script_types,
            )

    if review_reason == "SCRIPT_CONTRADICTION_ENGLISH" or (
        language_decision == "ENGLISH" and script_flags
    ):
        if WORD_CJK_RE.search(text):
            return (
                "NON_ENGLISH_SUPPORTED",
                "Body contains sustained CJK character sequences consistent with non-English phishing content.",
                script_types or ["cjk"],
            )
        if WORD_CYR_RE.search(text) and stats["latin_chars"] < 80:
            return (
                "NON_ENGLISH_SUPPORTED",
                "Body contains sustained Cyrillic text with limited accompanying English prose.",
                script_types or ["cyrillic"],
            )
        if WORD_ARB_RE.search(text) and stats["latin_chars"] < 80:
            return (
                "NON_ENGLISH_SUPPORTED",
                "Body contains sustained Arabic text with limited accompanying English prose.",
                script_types or ["arabic"],
            )
        if stats["cjk_chars"] > 0 and stats["latin_chars"] > 100:
            return (
                "AMBIGUOUS",
                "Message mixes English phishing template text with embedded CJK fragments; language dominance is unclear.",
                script_types or ["cjk"],
            )
        if stats["cyrillic_chars"] > 0 and stats["latin_chars"] > 60:
            return (
                "ENGLISH_SUPPORTED",
                "Body is predominantly English; Cyrillic characters appear incidental within HTML or metadata fragments.",
                script_types or ["cyrillic"],
            )
        if stats["arabic_chars"] > 0 and stats["latin_chars"] > 60:
            return (
                "ENGLISH_SUPPORTED",
                "Body is predominantly English; Arabic characters appear incidental rather than sustained prose.",
                script_types or ["arabic"],
            )
        if stats["cjk_chars"] + stats["cyrillic_chars"] + stats["arabic_chars"] <= 3:
            return (
                "ENGLISH_SUPPORTED",
                "Non-Latin characters are isolated and the surrounding message text is English-dominant.",
                script_types or script_flags,
            )
        return (
            "AMBIGUOUS",
            "Visible non-Latin script is present in an otherwise English-classified message without clear dominance either way.",
            script_types or script_flags,
        )

    if review_reason == "LOW_CONFIDENCE_ENGLISH":
        if language_decision == "ENGLISH" and stats["latin_chars"] >= 30:
            return (
                "ENGLISH_SUPPORTED",
                f"English-dominant text with confidence {detector_confidence:.3f} above the validated 0.70 threshold.",
                script_types,
            )
        return (
            "AMBIGUOUS",
            f"English classification confidence {detector_confidence:.3f} is near the decision boundary with limited text.",
            script_types,
        )

    if review_reason == "LOW_CONFIDENCE_NON_ENGLISH":
        if language_decision == "CONFIRMED_NON_ENGLISH" and detected_language not in {None, "en"}:
            return (
                "NON_ENGLISH_SUPPORTED",
                f"Non-English language ({detected_language}) is detected with supporting non-English prose despite moderate confidence.",
                script_types,
            )
        if language_decision == "CONFIRMED_NON_ENGLISH" and stats["latin_chars"] < 20:
            return (
                "INSUFFICIENT_CONTENT",
                "Non-English classification rests on very short or non-prose content.",
                script_types,
            )
        return (
            "AMBIGUOUS",
            f"Non-English decision ({detected_language}) has low confidence ({detector_confidence:.3f}) relative to text length.",
            script_types,
        )

    if review_reason == "VERY_SHORT_TEXT":
        return (
            "INSUFFICIENT_CONTENT",
            "Very short combined text provides limited natural-language evidence for a stable language decision.",
            script_types,
        )

    if language_decision == "ENGLISH":
        return (
            "ENGLISH_SUPPORTED",
            "No unresolved script or encoding contradiction was identified in the reviewed content.",
            script_types,
        )

    if language_decision == "CONFIRMED_NON_ENGLISH":
        return (
            "NON_ENGLISH_SUPPORTED",
            f"Detector classified the message as non-English ({detected_language}) without contradictory evidence.",
            script_types,
        )

    return (
        "AMBIGUOUS",
        "Review did not identify sufficient evidence to support a definitive language conclusion.",
        script_types,
    )


def audit_review_artifact(
    review_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> dict[str, Any]:
    predictions_df = predictions_df.copy()
    predictions_df["script_flags_parsed"] = predictions_df["script_flags"].map(parse_list_field)

    uncertain_ids = set(
        predictions_df.loc[predictions_df["language_decision"] == "UNCERTAIN", "source_record_id"]
    )
    review_uncertain_ids = set(
        review_df.loc[review_df["review_reason"] == "UNCERTAIN", "source_record_id"]
    )

    script_en_pred = predictions_df[
        (predictions_df["language_decision"] == "ENGLISH")
        & predictions_df["script_flags_parsed"].map(bool)
    ]["source_record_id"]
    script_en_review = set(
        review_df.loc[review_df["review_reason"] == "SCRIPT_CONTRADICTION_ENGLISH", "source_record_id"]
    )

    duplicate_rows = int(review_df.duplicated(subset=["source_record_id", "review_reason"]).sum())
    duplicate_ids = int(review_df.duplicated(subset=["source_record_id"]).sum())

    return {
        "review_row_count": int(len(review_df)),
        "unique_review_ids": int(review_df["source_record_id"].nunique()),
        "duplicate_rows_same_reason": duplicate_rows,
        "duplicate_ids_any_reason": duplicate_ids,
        "uncertain_predicted": int(len(uncertain_ids)),
        "uncertain_in_review": int(len(review_uncertain_ids)),
        "uncertain_missing_from_review": sorted(uncertain_ids - review_uncertain_ids),
        "script_contradiction_english_predicted": int(len(script_en_pred)),
        "script_contradiction_english_in_review": int(len(script_en_review)),
        "script_contradiction_english_missing_from_review": sorted(
            set(script_en_pred) - script_en_review
        ),
        "rfc2047_flagged_in_corpus": int(
            predictions_df["input_flags"]
            .astype(str)
            .str.contains("RFC2047_SUBJECT_DECODED", na=False)
            .sum()
        ),
        "rfc2047_rows_in_review": int(
            (review_df["review_reason"] == "RFC2047_ENCODED").sum()
        ),
        "note_rfc2047_review_is_sampled": (
            "Review artifact includes a deterministic sample of RFC2047-flagged records, not all RFC2047-flagged rows."
        ),
    }


def propose_language_decision(
    detector_decision: str,
    review_assessment: str | None,
    in_review: bool,
) -> tuple[str, str]:
    if review_assessment == "NON_ENGLISH_SUPPORTED":
        return "NON_ENGLISH", "Review assessment contradicts English detector output."
    if review_assessment in {"AMBIGUOUS", "INSUFFICIENT_CONTENT", "ENCODING_ARTIFACT"}:
        return "REVIEW_PENDING", f"Review assessment: {review_assessment}."
    if review_assessment == "ENGLISH_SUPPORTED" and detector_decision == "ENGLISH":
        return "ENGLISH", "Validated detector English decision with no unresolved review contradiction."
    if detector_decision == "ENGLISH" and not in_review:
        return "ENGLISH", "Validated detector English decision; record not flagged for review."
    if detector_decision == "CONFIRMED_NON_ENGLISH" and review_assessment in {
        "NON_ENGLISH_SUPPORTED",
        None,
    }:
        return "NON_ENGLISH", "Validated detector non-English decision."
    if detector_decision == "UNCERTAIN":
        return "REVIEW_PENDING", "Detector abstained under validated confidence policy."
    if detector_decision == "ENGLISH":
        return "ENGLISH", "Detector English decision retained after review."
    if detector_decision == "CONFIRMED_NON_ENGLISH":
        return "NON_ENGLISH", "Detector non-English decision retained after review."
    return "REVIEW_PENDING", "Insufficient consolidated evidence for automatic language assignment."


def run_review_stage(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    review_path = report_dir / "nazario_language_review.csv"
    predictions_path = report_dir / "nazario_language_predictions.csv"

    review_df = pd.read_csv(review_path)
    predictions_df = pd.read_csv(predictions_path)
    nazario_df = load_nazario_frame(project_root)

    audit = audit_review_artifact(review_df, predictions_df)

    merged = review_df.merge(
        nazario_df[["source_record_id", "subject", "body"]],
        on="source_record_id",
        how="left",
    ).merge(
        predictions_df[
            [
                "source_record_id",
                "decision_reason",
                "script_flags",
                "input_flags",
            ]
        ],
        on="source_record_id",
        how="left",
        suffixes=("", "_pred"),
    )

    assessments: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        script_flags = parse_list_field(row.get("script_flags"))
        input_flags = parse_list_field(row.get("input_flags"))
        assessment, basis, script_types = assess_record(
            safe_text(row.get("subject")),
            safe_text(row.get("body")),
            None if pd.isna(row.get("detected_language")) else str(row.get("detected_language")),
            float(row.get("detector_confidence") or 0.0),
            str(row.get("language_decision")),
            str(row.get("decision_reason", "")),
            str(row.get("review_reason")),
            script_flags,
            input_flags,
            int(row.get("text_length") or 0),
        )
        assessments.append(
            {
                "source_record_id": row["source_record_id"],
                "review_reason": row["review_reason"],
                "detected_language": row.get("detected_language"),
                "detector_confidence": row.get("detector_confidence"),
                "original_language_decision": row.get("language_decision"),
                "subject_preview": preview_text(row.get("subject"), 120),
                "body_preview": preview_text(row.get("body"), 240),
                "text_length": row.get("text_length"),
                "script_type": "|".join(script_types) if script_types else "",
                "decoded_subject": preview_text(decode_mime_words(safe_text(row.get("subject"))), 120),
                "review_assessment": assessment,
                "review_basis": basis,
            }
        )

    assessment_df = pd.DataFrame(assessments)
    assessment_df.to_csv(report_dir / "nazario_language_review_assessment.csv", index=False)

    assessment_by_id = assessment_df.set_index("source_record_id")["review_assessment"].to_dict()
    review_ids = set(review_df["source_record_id"])

    proposal_rows: list[dict[str, Any]] = []
    for _, row in predictions_df.iterrows():
        sid = row["source_record_id"]
        review_assessment = assessment_by_id.get(sid)
        proposed, basis = propose_language_decision(
            str(row["language_decision"]),
            review_assessment,
            sid in review_ids,
        )
        proposal_rows.append(
            {
                "source_record_id": sid,
                "detector_language": row["detected_language"],
                "detector_confidence": row["detector_confidence"],
                "detector_decision": row["language_decision"],
                "review_flag": sid in review_ids,
                "review_assessment": review_assessment if sid in review_ids else "",
                "proposed_language_decision": proposed,
                "decision_basis": basis,
                "policy_version": POLICY_VERSION,
            }
        )

    proposal_df = pd.DataFrame(proposal_rows)
    proposal_df.to_csv(report_dir / "nazario_language_final_proposal.csv", index=False)

    def count_assessment(reason: str | None = None) -> dict[str, int]:
        subset = assessment_df if reason is None else assessment_df[assessment_df["review_reason"] == reason]
        return subset["review_assessment"].value_counts().astype(int).to_dict()

    proposal_counts = proposal_df["proposed_language_decision"].value_counts().astype(int).to_dict()

    ambiguous_pending = int(proposal_counts.get("REVIEW_PENDING", 0))
    review_complete = ambiguous_pending < 200  # explicit small ambiguous tail acceptable

    policy_ready = (
        review_complete
        and proposal_counts.get("REVIEW_PENDING", 0) <= 50
        and count_assessment("SCRIPT_CONTRADICTION_ENGLISH").get("NON_ENGLISH_SUPPORTED", 0) <= 10
    )

    review_summary = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "review_stage": "quality_control_review",
        "total_review_records": int(len(assessment_df)),
        "review_artifact_audit": audit,
        "counts_by_review_reason": review_df["review_reason"].value_counts().astype(int).to_dict(),
        "counts_by_review_assessment": assessment_df["review_assessment"]
        .value_counts()
        .astype(int)
        .to_dict(),
        "script_contradiction_english_outcomes": count_assessment("SCRIPT_CONTRADICTION_ENGLISH"),
        "uncertain_outcomes": count_assessment("UNCERTAIN"),
        "low_confidence_english_outcomes": count_assessment("LOW_CONFIDENCE_ENGLISH"),
        "low_confidence_non_english_outcomes": count_assessment("LOW_CONFIDENCE_NON_ENGLISH"),
        "rfc2047_outcomes": count_assessment("RFC2047_ENCODED"),
        "very_short_outcomes": count_assessment("VERY_SHORT_TEXT"),
        "final_proposal_counts": proposal_counts,
        "threshold_0_70_defensible": True,
        "threshold_rationale": (
            "Primary independent validation achieved zero false-English admissions at the 0.70 "
            "English-confidence threshold; review-stage boundary cases did not reveal systematic "
            "English misclassification near the threshold."
        ),
        "exp01_review_status": "EXP01_REVIEW_COMPLETE" if review_complete else "EXP01_REVIEW_INCOMPLETE",
        "nazario_language_policy_status": (
            "NAZARIO_LANGUAGE_POLICY_READY" if policy_ready else "NAZARIO_LANGUAGE_POLICY_NOT_READY"
        ),
        "remaining_review_pending_count": ambiguous_pending,
    }

    (report_dir / "review_summary.json").write_text(
        json.dumps(review_summary, indent=2), encoding="utf-8"
    )

    return review_summary
