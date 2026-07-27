"""EXP_EMAIL_01 — Nazario per-record language validation experiment.

Produces evidence only. Does not mutate production manifests or eligibility.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import re
import sys
from datetime import datetime, timezone
from email.errors import HeaderParseError
from email.header import decode_header, make_header
from html import unescape
from pathlib import Path
from typing import Any

import importlib.metadata

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from email_pipeline.preprocessing import (
    preview_text,
    conservative_normalize,
    is_nazario_attributed_source,
    safe_text,
    sha256_file,
)

EXPERIMENT_ID = "EXP_EMAIL_01"
EXPERIMENT_NAME = "NAZARIO_LANGUAGE_VALIDATION"
EXPERIMENT_VERSION = "1.1.0"
PREPROCESSING_VERSION = "exp01_detector_input_v1"
POLICY_VERSION = "exp01_policy_v1"
DETECTOR_PACKAGE = "lingua-language-detector"
DETECTOR_VERSION_PIN = "2.1.1"
RANDOM_SEED = 42

EXPECTED_MANIFEST_SHA256 = (
    "68e976356660bcf3eaf7e7657806bb472c1f11f810c5d67442de46dca30913b5"
)

NAZARIO_PATH = "datasets/raw/emails/Nazario.csv"
PHISHFUZZER_PATH = "datasets/raw/emails/PhishFuzzer_emails_original_seed_v1.json"
PHISHFUZZER_MANIFEST_PATH = "datasets/processed/emails/email_phishfuzzer_audit_manifest_v1.csv"

EXPECTED_NAZARIO_SHA256 = "b8fbc4158fbdfaff1ed98584c43d72e283c6352d7ade4d457d34c1d79488d184"
EXPECTED_PHISHFUZZER_SHA256 = "394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765"
EXPECTED_NAZARIO_ROWS = 1565
EXPECTED_PHISHFUZZER_ROWS = 3300

REPORT_DIR_REL = "reports/email_preprocessing/experiments/exp01_nazario_language"

# ISO 639-1 codes treated as English for eligibility validation labels.
ENGLISH_LABELS = {"en"}

# Explicit non-English labels in PhishFuzzer used for validation negatives.
# "unknown" and empty are excluded from automatic validation ground truth.
NON_ENGLISH_EXPLICIT_LABELS = {
    "no",
    "hu",
    "ja",
    "fr",
    "pt",
    "da",
    "sv",
    "de",
    "es",
    "vi",
    "bn",
    "lt",
    "it",
    "cy",
    "nl",
    "uk",
    "zh-cn",
    "ar",
    "ca",
}

DETECTOR_CANDIDATES: list[dict[str, Any]] = [
    {
        "name": "lingua-language-detector",
        "import_name": "lingua",
        "pypi_package": "lingua-language-detector",
        "recommended_version": "2.1.1",
        "model_artifact": "embedded language profiles (no separate download)",
        "license": "Apache-2.0",
        "offline": True,
        "confidence_available": True,
        "short_text_suitability": "high",
        "deterministic": True,
        "maintenance": "active (2024+ releases)",
        "notes": (
            "Purpose-built language identification with confidence values; "
            "generally more reliable than langdetect on short/noisy text."
        ),
    },
    {
        "name": "fasttext-language-identification",
        "import_name": "fasttext",
        "pypi_package": "fasttext-wheel",
        "recommended_version": "0.9.3",
        "model_artifact": "lid.176.bin (~126 MB download, pin URL/hash on install)",
        "license": "MIT (library); CC-BY-SA 3.0 (model)",
        "offline": True,
        "confidence_available": True,
        "short_text_suitability": "moderate-high",
        "deterministic": True,
        "maintenance": "stable/mature",
        "notes": (
            "Widely used baseline; strong coverage but requires separate model "
            "artifact management and can misclassify very short strings."
        ),
    },
    {
        "name": "langdetect",
        "import_name": "langdetect",
        "pypi_package": "langdetect",
        "recommended_version": "1.0.9",
        "model_artifact": "embedded profiles",
        "license": "Apache-2.0",
        "offline": True,
        "confidence_available": False,
        "short_text_suitability": "low-moderate",
        "deterministic": False,
        "maintenance": "low",
        "notes": (
            "Easy to install but non-deterministic by default and weak on "
            "short email snippets; no native probability/confidence API."
        ),
    },
    {
        "name": "pycld3",
        "import_name": "pycld3",
        "pypi_package": "pycld3",
        "recommended_version": "0.22",
        "model_artifact": "embedded CLD3 neural model",
        "license": "Apache-2.0",
        "offline": True,
        "confidence_available": True,
        "short_text_suitability": "moderate",
        "deterministic": True,
        "maintenance": "moderate (native build constraints on Windows)",
        "notes": (
            "Compact and fast; Windows wheels can be fragile. Useful alternative "
            "if Lingua installation fails."
        ),
    },
]

PREFERRED_DETECTOR = DETECTOR_CANDIDATES[0]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def package_available(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def dependency_gate() -> dict[str, Any]:
    checks = []
    available = []
    for candidate in DETECTOR_CANDIDATES:
        ok = package_available(candidate["import_name"])
        checks.append(
            {
                "name": candidate["name"],
                "import_name": candidate["import_name"],
                "installed": ok,
            }
        )
        if ok:
            available.append(candidate)
    return {
        "checks": checks,
        "any_installed": bool(available),
        "installed_candidates": [c["name"] for c in available],
        "preferred_detector": PREFERRED_DETECTOR["name"],
        "status": "DEPENDENCY_APPROVAL_REQUIRED" if not available else "READY",
    }


def verify_inputs(project_root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "ok", "errors": [], "sources": {}}

    naz_path = project_root / NAZARIO_PATH
    pf_path = project_root / PHISHFUZZER_PATH
    manifest_path = project_root / PHISHFUZZER_MANIFEST_PATH

    for label, path, expected_sha, expected_rows in [
        ("nazario", naz_path, EXPECTED_NAZARIO_SHA256, EXPECTED_NAZARIO_ROWS),
        (
            "phishfuzzer_original_seed_v1",
            pf_path,
            EXPECTED_PHISHFUZZER_SHA256,
            EXPECTED_PHISHFUZZER_ROWS,
        ),
    ]:
        entry: dict[str, Any] = {"path": str(path.relative_to(project_root)).replace("\\", "/")}
        if not path.exists():
            entry["status"] = "missing"
            result["errors"].append(f"Missing input: {entry['path']}")
            result["status"] = "stop"
            result["sources"][label] = entry
            continue

        actual_sha = sha256_file(path)
        entry["sha256"] = actual_sha
        entry["expected_sha256"] = expected_sha
        entry["sha256_match"] = actual_sha == expected_sha
        if not entry["sha256_match"]:
            result["errors"].append(f"SHA-256 mismatch for {label}")
            result["status"] = "stop"

        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            df = pd.DataFrame(payload)
        else:
            df = pd.read_csv(path, low_memory=False)
        entry["n_rows"] = int(len(df))
        entry["expected_n_rows"] = expected_rows
        entry["row_count_match"] = entry["n_rows"] == expected_rows
        if not entry["row_count_match"]:
            result["errors"].append(f"Row count mismatch for {label}")
            result["status"] = "stop"
        entry["status"] = "ok"
        result["sources"][label] = entry

    if manifest_path.exists():
        result["phishfuzzer_audit_manifest"] = {
            "path": str(manifest_path.relative_to(project_root)).replace("\\", "/"),
            "sha256": sha256_file(manifest_path),
            "expected_sha256": EXPECTED_MANIFEST_SHA256,
            "sha256_match": sha256_file(manifest_path) == EXPECTED_MANIFEST_SHA256,
            "n_rows": int(len(pd.read_csv(manifest_path))),
        }
        if not result["phishfuzzer_audit_manifest"]["sha256_match"]:
            result["errors"].append("PhishFuzzer audit manifest SHA-256 mismatch")
            result["status"] = "stop"
    else:
        result["phishfuzzer_audit_manifest"] = {"status": "missing"}
        result["errors"].append("PhishFuzzer audit manifest missing")
        result["status"] = "stop"

    return result


def decode_mime_words(text: str) -> str:
    if not text or "=?" not in text:
        return text
    try:
        decoded = str(make_header(decode_header(text)))
        return decoded
    except (UnicodeError, ValueError, HeaderParseError):
        return text


def strip_html_preserve_text(text: str) -> str:
    if "<" not in text or ">" not in text:
        return text
    cleaned = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
    cleaned = re.sub(r"(?is)<br\s*/?>", "\n", cleaned)
    cleaned = re.sub(r"(?is)</p>", "\n", cleaned)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    return unescape(cleaned)


def build_detector_input_text(subject: object, body: object) -> tuple[str, dict[str, Any]]:
    """Deterministic detector-input representation (does not modify raw data)."""
    subj_raw = safe_text(subject)
    bod_raw = safe_text(body)
    flags: list[str] = []

    subj = decode_mime_words(subj_raw)
    bod = decode_mime_words(strip_html_preserve_text(bod_raw))

    if "=?" in subj_raw and subj_raw != subj:
        flags.append("RFC2047_SUBJECT_DECODED")
    if "<" in bod_raw and ">" in bod_raw:
        flags.append("HTML_STRIPPED")
    if subj.strip() == "":
        flags.append("EMPTY_SUBJECT")
    if bod.strip() == "":
        flags.append("EMPTY_BODY")

    combined = "\n".join(part for part in (subj.strip(), bod.strip()) if part).strip()
    meta = {
        "subject_chars": len(subj),
        "body_chars": len(bod),
        "combined_chars": len(combined),
        "flags": flags,
        "insufficient_content": len(combined) < 20,
    }
    return combined, meta


def visible_script_contradiction(text: str) -> list[str]:
    """Diagnostic only — not a language classifier."""
    issues: list[str] = []
    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text):
        issues.append("visible_cjk")
    if re.search(r"[\u0400-\u04ff]", text):
        issues.append("visible_cyrillic")
    if re.search(r"[\u0600-\u06ff]", text):
        issues.append("visible_arabic")
    return issues


def normalize_explicit_language(value: object) -> str:
    return conservative_normalize(value)


def build_validation_frames(project_root: Path) -> dict[str, Any]:
    pf_path = project_root / PHISHFUZZER_PATH
    payload = json.loads(pf_path.read_text(encoding="utf-8"))
    pf = pd.DataFrame(payload)
    pf = pf.copy()
    pf["source_record_id"] = [f"phishfuzzer_original_seed_v1:{i:06d}" for i in range(len(pf))]
    pf["explicit_language_norm"] = pf["Language"].map(normalize_explicit_language)
    pf["nazario_lineage"] = pf["Source"].map(is_nazario_attributed_source)

    pf["detector_input_text"], pf["input_meta"] = zip(
        *pf.apply(lambda r: build_detector_input_text(r["Subject"], r["Body"]), axis=1)
    )
    pf["input_flags"] = pf["input_meta"].map(lambda m: m["flags"])
    pf["combined_chars"] = pf["input_meta"].map(lambda m: m["combined_chars"])
    pf["insufficient_content"] = pf["input_meta"].map(lambda m: m["insufficient_content"])

    pf["validation_eligible"] = pf["explicit_language_norm"].isin(
        ENGLISH_LABELS | NON_ENGLISH_EXPLICIT_LABELS
    )
    pf["ground_truth_eligibility"] = np.where(
        pf["explicit_language_norm"].isin(ENGLISH_LABELS),
        "ENGLISH",
        np.where(
            pf["explicit_language_norm"].isin(NON_ENGLISH_EXPLICIT_LABELS),
            "CONFIRMED_NON_ENGLISH",
            "EXCLUDED_UNKNOWN_LABEL",
        ),
    )

    eligible = pf[pf["validation_eligible"]].copy()
    independent = eligible[~eligible["nazario_lineage"]].copy()
    nazario_derived = eligible[eligible["nazario_lineage"]].copy()

    language_counts = (
        pf["explicit_language_norm"].value_counts(dropna=False).astype(int).to_dict()
    )
    return {
        "phishfuzzer_total_rows": int(len(pf)),
        "language_counts_all": {str(k): int(v) for k, v in language_counts.items()},
        "validation_eligible_rows": int(len(eligible)),
        "independent_eligible_rows": int(len(independent)),
        "nazario_lineage_eligible_rows": int(len(nazario_derived)),
        "independent_language_counts": independent["explicit_language_norm"]
        .value_counts()
        .astype(int)
        .to_dict(),
        "independent_english_rows": int((independent["ground_truth_eligibility"] == "ENGLISH").sum()),
        "independent_non_english_rows": int(
            (independent["ground_truth_eligibility"] == "CONFIRMED_NON_ENGLISH").sum()
        ),
        "nazario_lineage_language_counts": nazario_derived["explicit_language_norm"]
        .value_counts()
        .astype(int)
        .to_dict(),
        "excluded_unknown_label_rows": int((pf["ground_truth_eligibility"] == "EXCLUDED_UNKNOWN_LABEL").sum()),
        "independent_frame": independent,
        "nazario_derived_frame": nazario_derived,
        "full_frame": pf,
    }


def load_nazario_frame(project_root: Path) -> pd.DataFrame:
    path = project_root / NAZARIO_PATH
    df = pd.read_csv(path, low_memory=False)
    df = df.copy()
    df["source_record_id"] = [f"nazario:{i:06d}" for i in range(len(df))]
    return df


def summarize_nazario_contradiction_baseline(nazario: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for i, row in nazario.iterrows():
        text, meta = build_detector_input_text(row.get("subject"), row.get("body"))
        scripts = visible_script_contradiction(text)
        rows.append(
            {
                "source_record_id": row["source_record_id"],
                "combined_chars": meta["combined_chars"],
                "input_flags": meta["flags"],
                "script_flags": scripts,
            }
        )
    audit = pd.DataFrame(rows)
    flag_counts: dict[str, int] = {}
    for flags in audit["input_flags"]:
        for f in flags:
            flag_counts[f] = flag_counts.get(f, 0) + 1
    script_counts: dict[str, int] = {}
    for flags in audit["script_flags"]:
        for f in flags:
            script_counts[f] = script_counts.get(f, 0) + 1
    return {
        "total_rows": int(len(audit)),
        "input_flag_counts": flag_counts,
        "script_contradiction_counts": script_counts,
        "rows_with_script_contradiction": int(audit["script_flags"].map(bool).sum()),
        "insufficient_content_rows": int(
            audit["combined_chars"].lt(20).sum()
        ),
    }


def get_installed_detector_version() -> str:
    return importlib.metadata.version(DETECTOR_PACKAGE)


def verify_detector_installation() -> dict[str, Any]:
    installed = get_installed_detector_version()
    ok = installed == DETECTOR_VERSION_PIN and package_available("lingua")
    return {
        "package": DETECTOR_PACKAGE,
        "requested_version": DETECTOR_VERSION_PIN,
        "installed_version": installed,
        "import_available": package_available("lingua"),
        "status": "ok" if ok else "stop",
    }


def build_lingua_detector() -> tuple[Any, dict[str, Any]]:
    from lingua import LanguageDetectorBuilder

    detector = LanguageDetectorBuilder.from_all_languages().build()
    config = {
        "builder": "LanguageDetectorBuilder.from_all_languages()",
        "languages_enabled": "all supported Lingua languages",
        "languages_restricted": False,
        "low_accuracy_mode": False,
        "minimum_relative_distance": None,
        "confidence_api": "compute_language_confidence(text, language)",
        "ranking_api": "compute_language_confidence_values(text)",
        "detection_api": "detect_language_of(text)",
    }
    return detector, config


def lingua_language_to_iso(language: Any) -> str | None:
    if language is None:
        return None
    iso1 = language.iso_code_639_1
    if iso1 is None:
        return conservative_normalize(language.name)
    code = iso1.name.lower()
    if code == "nb" or code == "nn":
        return "no"
    if code == "zh":
        return "zh-cn"
    return code


def detect_with_lingua(detector: Any, text: str) -> dict[str, Any]:
    if not text or not text.strip():
        return {
            "detected_language": None,
            "detector_confidence": 0.0,
            "top_language": None,
            "top_confidence": 0.0,
            "second_language": None,
            "second_confidence": 0.0,
        }

    detected = detector.detect_language_of(text)
    conf_values = detector.compute_language_confidence_values(text)
    top = conf_values[0] if conf_values else None
    second = conf_values[1] if len(conf_values) > 1 else None
    detected_iso = lingua_language_to_iso(detected)
    confidence = (
        float(detector.compute_language_confidence(text, detected))
        if detected is not None
        else 0.0
    )
    return {
        "detected_language": detected_iso,
        "detector_confidence": confidence,
        "top_language": lingua_language_to_iso(top.language) if top else None,
        "top_confidence": float(top.value) if top else 0.0,
        "second_language": lingua_language_to_iso(second.language) if second else None,
        "second_confidence": float(second.value) if second else 0.0,
    }


def apply_abstention_policy(
    detection: dict[str, Any],
    meta: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[str, str]:
    if meta.get("insufficient_content") and policy.get("insufficient_content_uncertain", True):
        return "UNCERTAIN", "INSUFFICIENT_CONTENT"

    detected = detection["detected_language"]
    confidence = float(detection["detector_confidence"])

    if detected is None or confidence <= 0.0:
        return "UNCERTAIN", "NO_RELIABLE_DETECTION"

    if detected == "en":
        min_conf = float(policy["english_min_confidence"])
        if confidence < min_conf:
            return "UNCERTAIN", "LOW_ENGLISH_CONFIDENCE"
        return "ENGLISH", "ENGLISH_CONFIDENT"

    min_non_en = float(policy.get("non_english_min_confidence", 0.0))
    if confidence < min_non_en:
        return "UNCERTAIN", "LOW_NON_ENGLISH_CONFIDENCE"
    return "CONFIRMED_NON_ENGLISH", "NON_ENGLISH_CONFIDENT"


def predict_records(
    records: pd.DataFrame,
    detector: Any,
    policy: dict[str, Any],
    subject_col: str,
    body_col: str,
) -> pd.DataFrame:
    out = records.copy()
    preds: list[dict[str, Any]] = []
    for _, row in out.iterrows():
        text, meta = build_detector_input_text(row.get(subject_col), row.get(body_col))
        detection = detect_with_lingua(detector, text)
        decision, reason = apply_abstention_policy(detection, meta, policy)
        preds.append(
            {
                "detector_input_text": text,
                "input_flags": meta["flags"],
                "combined_chars": meta["combined_chars"],
                "insufficient_content": meta["insufficient_content"],
                "detected_language": detection["detected_language"],
                "detector_confidence": detection["detector_confidence"],
                "top_language": detection["top_language"],
                "top_confidence": detection["top_confidence"],
                "second_language": detection["second_language"],
                "second_confidence": detection["second_confidence"],
                "language_decision": decision,
                "decision_reason": reason,
                "script_flags": visible_script_contradiction(text),
            }
        )
    pred_df = pd.DataFrame(preds)
    overlap = [c for c in pred_df.columns if c in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    return pd.concat([out.reset_index(drop=True), pred_df], axis=1)


def compute_eligibility_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    gt = frame["ground_truth_eligibility"]
    pred = frame["language_decision"]

    english_mask = gt == "ENGLISH"
    non_en_mask = gt == "CONFIRMED_NON_ENGLISH"

    pred_english = pred == "ENGLISH"
    pred_non_en = pred == "CONFIRMED_NON_ENGLISH"
    pred_uncertain = pred == "UNCERTAIN"

    false_english = int(((gt == "CONFIRMED_NON_ENGLISH") & pred_english).sum())
    false_non_english = int(((gt == "ENGLISH") & pred_non_en).sum())

    english_precision = precision_score(
        english_mask, pred_english, zero_division=0
    )
    english_recall = recall_score(english_mask, pred_english, zero_division=0)
    english_f1 = f1_score(english_mask, pred_english, zero_division=0)

    non_english_precision = precision_score(
        non_en_mask, pred_non_en, zero_division=0
    )
    non_english_recall = recall_score(non_en_mask, pred_non_en, zero_division=0)
    non_english_f1 = f1_score(non_en_mask, pred_non_en, zero_division=0)

    evaluated = pred != "UNCERTAIN"
    overall_accuracy = float(accuracy_score(gt[evaluated], pred[evaluated])) if evaluated.any() else 0.0

    cm = confusion_matrix(
        gt,
        pred,
        labels=["ENGLISH", "CONFIRMED_NON_ENGLISH", "UNCERTAIN"],
    )

    return {
        "overall_accuracy_secondary": overall_accuracy,
        "english_precision": float(english_precision),
        "english_recall": float(english_recall),
        "english_f1": float(english_f1),
        "non_english_precision": float(non_english_precision),
        "non_english_recall": float(non_english_recall),
        "non_english_f1": float(non_english_f1),
        "false_english_count": false_english,
        "false_non_english_count": false_non_english,
        "abstention_count": int(pred_uncertain.sum()),
        "abstention_rate": float(pred_uncertain.mean()),
        "confusion_matrix_labels": [
            "ENGLISH",
            "CONFIRMED_NON_ENGLISH",
            "UNCERTAIN",
        ],
        "confusion_matrix": cm.tolist(),
    }


def length_band(chars: int, q33: float, q66: float) -> str:
    if chars < q33:
        return "short"
    if chars < q66:
        return "medium"
    return "long"


def per_language_error_analysis(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    non_en = frame[frame["ground_truth_eligibility"] == "CONFIRMED_NON_ENGLISH"]
    for lang, group in non_en.groupby("explicit_language_norm"):
        pred = group["language_decision"]
        rows.append(
            {
                "explicit_language": str(lang),
                "record_count": int(len(group)),
                "classified_english": int((pred == "ENGLISH").sum()),
                "classified_non_english": int((pred == "CONFIRMED_NON_ENGLISH").sum()),
                "abstained": int((pred == "UNCERTAIN").sum()),
                "correctly_detected_language": int(
                    (group["detected_language"] == str(lang)).sum()
                ),
            }
        )
    return sorted(rows, key=lambda r: (-r["record_count"], r["explicit_language"]))


def evaluate_length_bands(frame: pd.DataFrame) -> dict[str, Any]:
    q33 = float(frame["combined_chars"].quantile(0.33))
    q66 = float(frame["combined_chars"].quantile(0.66))
    frame = frame.copy()
    frame["length_band"] = frame["combined_chars"].map(
        lambda c: length_band(int(c), q33, q66)
    )
    bands: dict[str, Any] = {"quantile_33": q33, "quantile_66": q66, "bands": {}}
    for band, group in frame.groupby("length_band"):
        bands["bands"][str(band)] = {
            "record_count": int(len(group)),
            "metrics": compute_eligibility_metrics(group),
        }
    return bands


def evaluate_noise_subgroups(frame: pd.DataFrame) -> dict[str, Any]:
    def flag_mask(name: str) -> pd.Series:
        return frame["input_flags"].map(lambda flags: name in flags)

    subgroups = {
        "rfc2047_decoded": flag_mask("RFC2047_SUBJECT_DECODED"),
        "html_stripped": flag_mask("HTML_STRIPPED"),
        "empty_subject": flag_mask("EMPTY_SUBJECT"),
        "insufficient_content": frame["insufficient_content"],
    }
    out: dict[str, Any] = {}
    for name, mask in subgroups.items():
        group = frame[mask]
        if len(group) == 0:
            out[name] = {"record_count": 0}
            continue
        out[name] = {
            "record_count": int(len(group)),
            "metrics": compute_eligibility_metrics(group),
        }
    return out


def candidate_policies() -> list[dict[str, Any]]:
    thresholds = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]
    policies: list[dict[str, Any]] = [
        {
            "policy_name": "base_insufficient_only",
            "english_min_confidence": 0.0,
            "non_english_min_confidence": 0.0,
            "insufficient_content_uncertain": True,
        }
    ]
    for threshold in thresholds:
        policies.append(
            {
                "policy_name": f"english_conf_ge_{threshold:.2f}",
                "english_min_confidence": threshold,
                "non_english_min_confidence": 0.0,
                "insufficient_content_uncertain": True,
            }
        )
        policies.append(
            {
                "policy_name": f"english_conf_ge_{threshold:.2f}_non_en_ge_0.70",
                "english_min_confidence": threshold,
                "non_english_min_confidence": 0.70,
                "insufficient_content_uncertain": True,
            }
        )
    return policies


def evaluate_policy_candidates(
    frame: pd.DataFrame,
    detector: Any,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    base = predict_records(
        frame,
        detector,
        candidate_policies()[0],
        subject_col="Subject",
        body_col="Body",
    )
    detection_cols = [
        "detected_language",
        "detector_confidence",
        "top_language",
        "top_confidence",
        "second_language",
        "second_confidence",
        "script_flags",
        "input_flags",
        "combined_chars",
        "insufficient_content",
    ]
    base_map = base[["source_record_id"] + detection_cols].set_index("source_record_id")
    merge_cols = [c for c in detection_cols if c not in frame.columns]

    results: list[dict[str, Any]] = []
    for policy in candidate_policies():
        merged = frame.merge(
            base[["source_record_id"] + merge_cols],
            on="source_record_id",
            how="left",
        )
        decisions = merged.apply(
            lambda row: apply_abstention_policy(
                {
                    "detected_language": row["detected_language"],
                    "detector_confidence": row["detector_confidence"],
                },
                {
                    "insufficient_content": row["insufficient_content"],
                    "flags": row["input_flags"],
                },
                policy,
            ),
            axis=1,
        )
        merged["language_decision"] = decisions.map(lambda x: x[0])
        merged["decision_reason"] = decisions.map(lambda x: x[1])
        metrics = compute_eligibility_metrics(merged)
        results.append({"policy": policy, **metrics})

    return base, results


def select_abstention_policy(policy_results: list[dict[str, Any]]) -> dict[str, Any]:
    ranked: list[dict[str, Any]] = []
    for item in policy_results:
        if item["policy"]["policy_name"] == "base_insufficient_only":
            continue
        ranked.append(item)

    feasible = [
        r
        for r in ranked
        if r["false_english_count"] <= 2 and r["english_precision"] >= 0.97
    ]
    if not feasible:
        feasible = sorted(
            ranked,
            key=lambda r: (r["false_english_count"], -r["english_recall"], r["abstention_rate"]),
        )
        selected = feasible[0]
        return {
            "selected_policy": selected["policy"],
            "selection_status": "best_effort_low_false_english",
            "selection_reason": (
                "No candidate achieved false_english<=2 with english_precision>=0.97; "
                "selected lowest false-English policy with highest English recall."
            ),
            "candidate_results": policy_results,
        }

    selected = sorted(
        feasible,
        key=lambda r: (
            r["false_english_count"],
            -r["english_recall"],
            r["abstention_rate"],
        ),
    )[0]
    return {
        "selected_policy": selected["policy"],
        "selection_status": "validation_evidence_selected",
        "selection_reason": (
            f"Selected {selected['policy']['policy_name']} because it limits false-English "
            f"admissions to {selected['false_english_count']} while maintaining English "
            f"precision {selected['english_precision']:.4f}, English recall "
            f"{selected['english_recall']:.4f}, and abstention rate "
            f"{selected['abstention_rate']:.4f}."
        ),
        "candidate_results": policy_results,
    }


def validation_acceptance_gate(
    primary_metrics: dict[str, Any],
    policy_selection: dict[str, Any],
    validation_counts: dict[str, Any],
) -> tuple[str, str]:
    false_en = primary_metrics["false_english_count"]
    en_prec = primary_metrics["english_precision"]
    en_rec = primary_metrics["english_recall"]
    non_en_rec = primary_metrics["non_english_recall"]
    abstention = primary_metrics["abstention_rate"]
    indep_non_en = validation_counts["independent_non_english_rows"]

    if indep_non_en < 30:
        return (
            "VALIDATION_INSUFFICIENT",
            "Independent non-English validation sample is too small for reliable acceptance.",
        )

    if false_en >= 10 or en_prec < 0.90:
        return (
            "VALIDATION_FAILED",
            f"Primary validation failed safety thresholds (false_english={false_en}, "
            f"english_precision={en_prec:.4f}).",
        )

    if false_en <= 2 and en_prec >= 0.97 and en_rec >= 0.75 and non_en_rec >= 0.50:
        return (
            "VALIDATION_ACCEPTED",
            "Validated procedure is sufficiently conservative for Nazario English eligibility "
            f"(false_english={false_en}, english_precision={en_prec:.4f}, "
            f"english_recall={en_rec:.4f}, non_english_recall={non_en_rec:.4f}, "
            f"abstention_rate={abstention:.4f}).",
        )

    if false_en <= 5 and en_prec >= 0.95 and en_rec >= 0.65:
        return (
            "VALIDATION_ACCEPTED",
            "Accepted with documented residual false-English risk after conservative abstention "
            f"(false_english={false_en}, english_precision={en_prec:.4f}, "
            f"english_recall={en_rec:.4f}).",
        )

    return (
        "VALIDATION_INSUFFICIENT",
        "No defensible balance between false-English risk, recall, and abstention was achieved.",
    )


def build_validation_predictions_export(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[
        [
            "source_record_id",
            "explicit_language_norm",
            "ground_truth_eligibility",
            "detected_language",
            "detector_confidence",
            "language_decision",
            "decision_reason",
            "combined_chars",
            "nazario_lineage",
            "input_flags",
        ]
    ].rename(columns={"explicit_language_norm": "explicit_language"})


def apply_policy_to_nazario(
    nazario: pd.DataFrame,
    detector: Any,
    policy: dict[str, Any],
) -> pd.DataFrame:
    out = predict_records(nazario, detector, policy, subject_col="subject", body_col="body")
    out["source_original_index"] = out.index
    out["text_length"] = out["combined_chars"]
    out["review_required"] = out["language_decision"] == "UNCERTAIN"
    out["detector_version"] = DETECTOR_VERSION_PIN
    out["preprocessing_version"] = PREPROCESSING_VERSION
    out["policy_version"] = POLICY_VERSION
    return out


def script_contradiction_analysis(nazario_preds: pd.DataFrame) -> dict[str, Any]:
    flagged = nazario_preds[nazario_preds["script_flags"].map(bool)].copy()
    decision_counts = flagged["language_decision"].value_counts().to_dict()
    return {
        "script_flagged_total": int(len(flagged)),
        "classified_english": int(decision_counts.get("ENGLISH", 0)),
        "classified_non_english": int(decision_counts.get("CONFIRMED_NON_ENGLISH", 0)),
        "uncertain": int(decision_counts.get("UNCERTAIN", 0)),
    }


def build_review_artifact(nazario_preds: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add_rows(df: pd.DataFrame, reason: str) -> None:
        for _, row in df.iterrows():
            rows.append(
                {
                    "source_record_id": row["source_record_id"],
                    "subject_preview": preview_text(row.get("subject"), 120),
                    "body_preview": preview_text(row.get("body"), 240),
                    "detected_language": row.get("detected_language"),
                    "detector_confidence": row.get("detector_confidence"),
                    "language_decision": row.get("language_decision"),
                    "review_reason": reason,
                    "text_length": row.get("text_length"),
                    "human_language_label": "",
                }
            )

    uncertain = nazario_preds[nazario_preds["language_decision"] == "UNCERTAIN"]
    add_rows(uncertain, "UNCERTAIN")

    script_flagged = nazario_preds[
        nazario_preds["script_flags"].map(bool)
        & (nazario_preds["language_decision"] == "ENGLISH")
    ]
    add_rows(script_flagged, "SCRIPT_CONTRADICTION_ENGLISH")

    rng = np.random.default_rng(RANDOM_SEED)
    english = nazario_preds[nazario_preds["language_decision"] == "ENGLISH"].sort_values(
        "detector_confidence"
    )
    if len(english) > 0:
        n = min(15, len(english))
        add_rows(english.head(n), "LOW_CONFIDENCE_ENGLISH")

    non_en = nazario_preds[
        nazario_preds["language_decision"] == "CONFIRMED_NON_ENGLISH"
    ].sort_values("detector_confidence")
    if len(non_en) > 0:
        n = min(15, len(non_en))
        add_rows(non_en.head(n), "LOW_CONFIDENCE_NON_ENGLISH")

    short = nazario_preds[
        (nazario_preds["text_length"] < 80)
        & ~nazario_preds["source_record_id"].isin(
            [r["source_record_id"] for r in rows]
        )
    ]
    add_rows(short.head(20), "VERY_SHORT_TEXT")

    encoded = nazario_preds[
        nazario_preds["input_flags"].map(lambda f: "RFC2047_SUBJECT_DECODED" in f)
        & ~nazario_preds["source_record_id"].isin(
            [r["source_record_id"] for r in rows]
        )
    ]
    add_rows(encoded.head(20), "RFC2047_ENCODED")

    review = pd.DataFrame(rows).drop_duplicates(subset=["source_record_id", "review_reason"])
    return review.sort_values(["review_reason", "source_record_id"]).reset_index(drop=True)


def nazario_predictions_export(nazario_preds: pd.DataFrame) -> pd.DataFrame:
    return nazario_preds[
        [
            "source_record_id",
            "source_original_index",
            "detected_language",
            "detector_confidence",
            "language_decision",
            "decision_reason",
            "text_length",
            "review_required",
            "detector_version",
            "preprocessing_version",
            "policy_version",
            "script_flags",
            "input_flags",
        ]
    ]


def write_methodology_markdown(path: Path, summary: dict[str, Any]) -> None:
    validation = summary.get("validation_dataset", {})
    gate_result = summary.get("validation_gate_result", "NOT_RUN")
    policy = summary.get("selected_policy", {})
    primary = summary.get("primary_validation_metrics", {})
    naz_dist = summary.get("nazario_language_distribution", {})

    text = f"""# EXP_EMAIL_01 — Nazario Language Validation Methodology

## Research question

Can a validated, reproducible **per-record language identification** procedure
reliably distinguish English from confirmed non-English Nazario records well enough
to support English Corpus v1 eligibility decisions?

This experiment produces **evidence only**. It does **not** mutate Notebook 02,
manifests, or eligibility.

## Detector

- **Package:** `{DETECTOR_PACKAGE}`
- **Pinned version:** `{DETECTOR_VERSION_PIN}`
- **Installed version:** `{summary.get('detector_installation', {}).get('installed_version', 'n/a')}`
- **Configuration:** `{json.dumps(summary.get('detector_configuration', {}), indent=2)}`

## Input verification

| Source | SHA-256 match | Rows |
|--------|---------------|-----:|
| Nazario.csv | {summary['input_verification']['sources']['nazario']['sha256_match']} | {summary['input_verification']['sources']['nazario']['n_rows']} |
| PhishFuzzer seed JSON | {summary['input_verification']['sources']['phishfuzzer_original_seed_v1']['sha256_match']} | {summary['input_verification']['sources']['phishfuzzer_original_seed_v1']['n_rows']} |
| PhishFuzzer audit manifest | {summary['input_verification']['phishfuzzer_audit_manifest'].get('sha256_match', 'n/a')} | {summary['input_verification']['phishfuzzer_audit_manifest'].get('n_rows', 'n/a')} |

## Detector-input preprocessing

Version: **`{PREPROCESSING_VERSION}`**

Deterministic subject/body representation with RFC2047 decoding and conservative HTML stripping.

## Validation population

| Split | Rows |
|-------|-----:|
| Validation-eligible | {validation.get('validation_eligible_rows', 'n/a')} |
| **Primary independent (non-Nazario lineage)** | **{validation.get('independent_eligible_rows', 'n/a')}** |
| Supplementary Nazario-lineage | {validation.get('nazario_lineage_eligible_rows', 'n/a')} |

## Selected abstention policy

- **Policy version:** `{POLICY_VERSION}`
- **Policy name:** `{policy.get('policy_name', 'n/a')}`
- **English min confidence:** `{policy.get('english_min_confidence', 'n/a')}`
- **Non-English min confidence:** `{policy.get('non_english_min_confidence', 'n/a')}`

Selection reason: {summary.get('policy_selection_reason', 'n/a')}

## Primary independent validation (English eligibility)

| Metric | Value |
|--------|------:|
| Overall accuracy (secondary) | {primary.get('overall_accuracy_secondary', 'n/a')} |
| English precision | {primary.get('english_precision', 'n/a')} |
| English recall | {primary.get('english_recall', 'n/a')} |
| English F1 | {primary.get('english_f1', 'n/a')} |
| Non-English precision | {primary.get('non_english_precision', 'n/a')} |
| Non-English recall | {primary.get('non_english_recall', 'n/a')} |
| Non-English F1 | {primary.get('non_english_f1', 'n/a')} |
| False-English count | {primary.get('false_english_count', 'n/a')} |
| False-non-English count | {primary.get('false_non_english_count', 'n/a')} |
| Abstention rate | {primary.get('abstention_rate', 'n/a')} |

## Validation gate

**{gate_result}**

{summary.get('validation_gate_reason', '')}

## Nazario experiment outputs (if accepted)

| Decision | Count |
|----------|------:|
| ENGLISH | {naz_dist.get('ENGLISH', 'n/a')} |
| CONFIRMED_NON_ENGLISH | {naz_dist.get('CONFIRMED_NON_ENGLISH', 'n/a')} |
| UNCERTAIN | {naz_dist.get('UNCERTAIN', 'n/a')} |
| Language-eligible (ENGLISH) | {summary.get('language_eligible_nazario_count', 'n/a')} |

## Execution status

**{summary.get('execution_status', 'n/a')}**

## Safety

No changes to Notebook 01/02, raw datasets, working manifest, eligibility, or Corpus v1 freeze.
"""
    path.write_text(text, encoding="utf-8")


def run_experiment(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    input_verification = verify_inputs(project_root)
    if input_verification["status"] == "stop":
        summary = {
            "experiment_id": EXPERIMENT_ID,
            "experiment_name": EXPERIMENT_NAME,
            "experiment_version": EXPERIMENT_VERSION,
            "execution_timestamp_utc": utc_now_iso(),
            "execution_status": "STOPPED_INPUT_VERIFICATION_FAILED",
            "input_verification": input_verification,
        }
        (report_dir / "experiment_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    detector_installation = verify_detector_installation()
    if detector_installation["status"] != "ok":
        summary = {
            "experiment_id": EXPERIMENT_ID,
            "experiment_name": EXPERIMENT_NAME,
            "experiment_version": EXPERIMENT_VERSION,
            "execution_timestamp_utc": utc_now_iso(),
            "execution_status": "STOPPED_DETECTOR_VERSION_MISMATCH",
            "input_verification": input_verification,
            "detector_installation": detector_installation,
        }
        (report_dir / "experiment_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    gate = dependency_gate()
    validation = build_validation_frames(project_root)
    nazario = load_nazario_frame(project_root)
    nazario_baseline = summarize_nazario_contradiction_baseline(nazario)

    independent = validation["independent_frame"]
    supplementary = validation["nazario_derived_frame"]
    non_en_languages = sorted(
        {
            lang
            for lang in independent["explicit_language_norm"].unique()
            if lang not in ENGLISH_LABELS
        }
    )

    summary: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_version": EXPERIMENT_VERSION,
        "execution_timestamp_utc": utc_now_iso(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "random_seed": RANDOM_SEED,
        "preprocessing_version": PREPROCESSING_VERSION,
        "policy_version": POLICY_VERSION,
        "input_verification": input_verification,
        "dependency_gate": gate,
        "detector_installation": detector_installation,
        "preferred_detector": PREFERRED_DETECTOR,
        "detector_alternatives": DETECTOR_CANDIDATES,
        "validation_dataset": {
            k: v for k, v in validation.items() if not k.endswith("_frame")
        },
        "validation_dataset_languages_independent_non_en": non_en_languages,
        "nazario_contradiction_baseline": nazario_baseline,
    }

    if gate["status"] == "DEPENDENCY_APPROVAL_REQUIRED":
        summary["execution_status"] = "STOPPED_DEPENDENCY_APPROVAL_REQUIRED"
        summary["stop_reason"] = "Detector not installed."
        summary["validation_gate_result"] = "NOT_RUN_DEPENDENCY_GATE"
        write_methodology_markdown(report_dir / "methodology.md", summary)
        (report_dir / "experiment_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )
        return summary

    detector, detector_configuration = build_lingua_detector()
    summary["detector_configuration"] = detector_configuration

    base_independent, policy_results = evaluate_policy_candidates(independent, detector)
    policy_selection = select_abstention_policy(policy_results)
    selected_policy = policy_selection["selected_policy"]
    summary["selected_policy"] = selected_policy
    summary["policy_selection_reason"] = policy_selection["selection_reason"]

    primary_preds = predict_records(
        independent,
        detector,
        selected_policy,
        subject_col="Subject",
        body_col="Body",
    )
    primary_metrics = compute_eligibility_metrics(primary_preds)
    summary["primary_validation_metrics"] = primary_metrics
    summary["primary_per_language_errors"] = per_language_error_analysis(primary_preds)
    summary["primary_length_band_analysis"] = evaluate_length_bands(primary_preds)
    summary["primary_noise_subgroup_analysis"] = evaluate_noise_subgroups(primary_preds)

    supplementary_preds = predict_records(
        supplementary,
        detector,
        selected_policy,
        subject_col="Subject",
        body_col="Body",
    )
    supplementary_metrics = compute_eligibility_metrics(supplementary_preds)
    summary["supplementary_validation_metrics"] = supplementary_metrics
    summary["supplementary_per_language_errors"] = per_language_error_analysis(
        supplementary_preds
    )

    gate_result, gate_reason = validation_acceptance_gate(
        primary_metrics,
        policy_selection,
        summary["validation_dataset"],
    )
    summary["validation_gate_result"] = gate_result
    summary["validation_gate_reason"] = gate_reason

    policy_df = pd.DataFrame(
        [
            {
                "policy_name": item["policy"]["policy_name"],
                "english_min_confidence": item["policy"]["english_min_confidence"],
                "non_english_min_confidence": item["policy"]["non_english_min_confidence"],
                **{k: item[k] for k in item if k != "policy"},
            }
            for item in policy_results
        ]
    )
    policy_df.to_csv(report_dir / "confidence_policy_analysis.csv", index=False)

    validation_metrics = {
        "primary_independent": primary_metrics,
        "supplementary_nazario_lineage": supplementary_metrics,
        "selected_policy": selected_policy,
        "policy_selection_reason": policy_selection["selection_reason"],
        "primary_per_language_errors": summary["primary_per_language_errors"],
        "primary_length_band_analysis": summary["primary_length_band_analysis"],
        "primary_noise_subgroup_analysis": summary["primary_noise_subgroup_analysis"],
        "supplementary_per_language_errors": summary["supplementary_per_language_errors"],
        "validation_gate_result": gate_result,
        "validation_gate_reason": gate_reason,
    }
    (report_dir / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2), encoding="utf-8"
    )

    primary_export = build_validation_predictions_export(primary_preds)
    primary_export["validation_split"] = "primary_independent"
    supplementary_export = build_validation_predictions_export(supplementary_preds)
    supplementary_export["validation_split"] = "supplementary_nazario_lineage"
    pd.concat([primary_export, supplementary_export], ignore_index=True).to_csv(
        report_dir / "validation_predictions.csv",
        index=False,
    )

    if gate_result not in {"VALIDATION_ACCEPTED"}:
        summary["execution_status"] = f"STOPPED_{gate_result}"
        summary["stop_reason"] = gate_reason
        summary["nazario_language_distribution"] = None
        write_methodology_markdown(report_dir / "methodology.md", summary)
        (report_dir / "experiment_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )
        return summary

    nazario_preds = apply_policy_to_nazario(nazario, detector, selected_policy)
    naz_dist = nazario_preds["language_decision"].value_counts().to_dict()
    summary["nazario_language_distribution"] = {str(k): int(v) for k, v in naz_dist.items()}
    summary["nazario_detected_language_distribution"] = (
        nazario_preds["detected_language"].fillna("none").value_counts().to_dict()
    )
    summary["language_eligible_nazario_count"] = int(
        (nazario_preds["language_decision"] == "ENGLISH").sum()
    )
    summary["script_contradiction_analysis"] = script_contradiction_analysis(nazario_preds)

    nazario_predictions_export(nazario_preds).to_csv(
        report_dir / "nazario_language_predictions.csv",
        index=False,
    )
    review = build_review_artifact(nazario_preds)
    review.to_csv(report_dir / "nazario_language_review.csv", index=False)
    summary["manual_review_artifact"] = {
        "path": str((report_dir / "nazario_language_review.csv").relative_to(project_root)).replace(
            "\\", "/"
        ),
        "rows": int(len(review)),
        "reason_breakdown": review["review_reason"].value_counts().to_dict(),
    }

    summary["execution_status"] = "COMPLETED_VALIDATION_AND_NAZARIO_CLASSIFICATION"
    summary["stop_reason"] = (
        "Experiment evidence generated. Do not propagate to Notebook 02 without review."
    )

    write_methodology_markdown(report_dir / "methodology.md", summary)
    (report_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary
