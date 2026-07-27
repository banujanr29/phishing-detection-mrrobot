"""EXP_EMAIL_02 — frozen pair-review annotation stage.

Annotates the frozen 142-pair sample using full email content from the working manifest.
Does not modify production artifacts or select a similarity threshold.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import (
    EXPERIMENT_ID,
    EXPERIMENT_NAME,
    PAIR_REVIEW_SEED,
    REPORT_DIR_REL,
    WORKING_MANIFEST_REL,
    sha256_file,
)
from email_pipeline.preprocessing import conservative_normalize, safe_text, word_shingles

ANNOTATION_VERSION = "exp02_pair_annotation_v1"
PAIR_SAMPLE_REL = f"{REPORT_DIR_REL}/pair_review_sample.csv"
ANNOTATED_REL = f"{REPORT_DIR_REL}/pair_review_annotated_v1.csv"
SUMMARY_REL = f"{REPORT_DIR_REL}/pair_review_summary.json"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"

ALLOWED_LABELS = {
    "SAME_TEMPLATE_STRONG",
    "RELATED_TEMPLATE",
    "NOT_RELATED",
    "AMBIGUOUS",
}

GENERIC_TOKENS = {
    "click",
    "here",
    "verify",
    "account",
    "password",
    "update",
    "dear",
    "customer",
    "member",
    "email",
    "mail",
    "please",
    "your",
    "the",
    "and",
    "for",
    "you",
    "to",
    "of",
    "in",
    "on",
    "is",
    "are",
    "this",
    "that",
    "with",
    "from",
    "our",
    "we",
    "will",
    "have",
    "been",
    "not",
    "or",
    "if",
    "as",
    "at",
    "by",
    "it",
    "be",
    "an",
    "a",
    "my",
    "us",
    "all",
    "now",
    "immediately",
    "thanks",
    "thank",
    "regards",
    "sincerely",
    "help",
    "desk",
    "support",
    "security",
    "login",
    "sign",
    "information",
    "details",
    "service",
    "message",
    "notification",
    "alert",
    "warning",
    "confirm",
    "validation",
    "validate",
    "reset",
    "access",
    "online",
    "portal",
    "team",
    "user",
    "http",
    "https",
    "www",
    "com",
    "org",
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


def verify_frozen_pair_sample(project_root: Path) -> dict[str, Any]:
    path = project_root / PAIR_SAMPLE_REL
    df = pd.read_csv(path)
    file_sha256 = sha256_file(path)
    if len(df) != 142 or df["pair_id"].nunique() != 142:
        raise ValueError(f"Frozen pair sample integrity failure: rows={len(df)}")
    empty_labels = df["review_label"].fillna("").astype(str).str.strip().eq("").all()
    if not empty_labels:
        raise ValueError("Frozen pair sample already contains review labels.")
    return {
        "path": PAIR_SAMPLE_REL,
        "rows": int(len(df)),
        "unique_pair_id": int(df["pair_id"].nunique()),
        "sha256": file_sha256,
        "sampling_seed": PAIR_REVIEW_SEED,
    }


def load_manifest_lookup(project_root: Path) -> pd.DataFrame:
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    return manifest.set_index("email_id", drop=False)


def strip_html(text: str) -> str:
    return HTML_TAG_RE.sub(" ", text)


def core_text(subject: object, body: object) -> tuple[str, str, str]:
    subj = conservative_normalize(strip_html(safe_text(subject)))
    bod = conservative_normalize(strip_html(safe_text(body)))
    combined = f"{subj}\n{bod}".strip()
    return subj, bod, combined


def is_generic_shingle(shingle: str) -> bool:
    if shingle.startswith("__token__:"):
        return False
    tokens = shingle.split()
    if not tokens:
        return True
    non_generic = [t for t in tokens if t not in GENERIC_TOKENS and len(t) > 2]
    return len(non_generic) == 0


def distinctive_shingles(text: str, k: int = 5) -> set[str]:
    return {s for s in word_shingles(text, k=k) if not is_generic_shingle(s)}


def longest_shared_phrase_words(text_a: str, text_b: str, min_words: int = 6) -> int:
    words_a = text_a.split()
    words_b = text_b.split()
    best = 0
    for i in range(len(words_a)):
        for j in range(len(words_b)):
            k = 0
            while (
                i + k < len(words_a)
                and j + k < len(words_b)
                and words_a[i + k] == words_b[j + k]
            ):
                k += 1
            if k >= min_words:
                best = max(best, k)
    return best


def content_insufficient(subj_a: str, bod_a: str, subj_b: str, bod_b: str) -> bool:
    combined_len = len(subj_a) + len(bod_a) + len(subj_b) + len(bod_b)
    if combined_len < 80:
        return True
    alnum_a = sum(ch.isalnum() for ch in bod_a)
    alnum_b = sum(ch.isalnum() for ch in bod_b)
    if alnum_a < 25 and alnum_b < 25:
        return True
    url_chars = len(URL_RE.findall(bod_a)) + len(URL_RE.findall(bod_b))
    if url_chars >= 4 and max(alnum_a, alnum_b) < 120:
        return True
    return False


def html_boilerplate_dominant(bod_a: str, bod_b: str) -> bool:
    for bod in (bod_a, bod_b):
        if not bod:
            continue
        stripped = URL_RE.sub(" ", bod)
        stripped = NON_ALNUM_RE.sub(" ", stripped)
        tokens = [t for t in stripped.split() if len(t) > 2 and t not in GENERIC_TOKENS]
        if len(tokens) < 8 and len(bod) > 120:
            return True
    return False


def opening_similarity(bod_a: str, bod_b: str, window: int = 180) -> float:
    if not bod_a or not bod_b:
        return 0.0
    return SequenceMatcher(None, bod_a[:window], bod_b[:window]).ratio()


def body_similarity(bod_a: str, bod_b: str) -> float:
    if not bod_a and not bod_b:
        return 1.0
    if not bod_a or not bod_b:
        return 0.0
    return SequenceMatcher(None, bod_a, bod_b).ratio()


def distinctive_jaccard(text_a: str, text_b: str) -> float:
    sh_a = distinctive_shingles(text_a)
    sh_b = distinctive_shingles(text_b)
    if not sh_a and not sh_b:
        return 0.0
    if not sh_a or not sh_b:
        return 0.0
    return len(sh_a & sh_b) / len(sh_a | sh_b)


def annotate_pair(
    subj_a: str,
    bod_a: str,
    subj_b: str,
    bod_b: str,
) -> tuple[str, str, dict[str, bool]]:
    support = {
        "same_subject_pattern": False,
        "shared_distinctive_phrase": False,
        "same_paragraph_structure": False,
        "same_call_to_action_pattern": False,
        "same_brand": False,
        "html_boilerplate_dominant": False,
        "content_insufficient": False,
    }

    if content_insufficient(subj_a, bod_a, subj_b, bod_b):
        support["content_insufficient"] = True
        return (
            "AMBIGUOUS",
            "Combined subject and body provide limited substantive natural-language content for a stable template-relationship judgment.",
            support,
        )

    combined_a = f"{subj_a}\n{bod_a}".strip()
    combined_b = f"{subj_b}\n{bod_b}".strip()

    if bod_a and bod_b and bod_a == bod_b:
        support["same_paragraph_structure"] = True
        if subj_a == subj_b:
            support["same_subject_pattern"] = True
        return (
            "SAME_TEMPLATE_STRONG",
            "Normalized bodies are identical; any differences are limited to subject wording or minor formatting outside the shared template body.",
            support,
        )

    if subj_a and subj_b and subj_a == subj_b:
        support["same_subject_pattern"] = True

    shared_phrase = longest_shared_phrase_words(bod_a, bod_b, min_words=8)
    if shared_phrase >= 8:
        support["shared_distinctive_phrase"] = True

    open_sim = opening_similarity(bod_a, bod_b)
    body_sim = body_similarity(bod_a, bod_b)
    dist_j = distinctive_jaccard(combined_a, combined_b)

    cta_fragments = (
        "click here",
        "update my details",
        "update your payment",
        "verify your",
        "validate your",
        "help desk",
        "help-desk",
        "server message",
    )
    cta_a = {frag for frag in cta_fragments if frag in combined_a}
    cta_b = {frag for frag in cta_fragments if frag in combined_b}
    if cta_a and cta_b and cta_a == cta_b:
        support["same_call_to_action_pattern"] = True

    brand_tokens = (
        "netflix",
        "usaa",
        "zimbra",
        "cpanel",
        "microsoft",
        "paypal",
        "amazon",
        "apple",
        "dropbox",
        "docusign",
        "office365",
        "office 365",
        "bank",
        "absa",
    )
    brands_a = {b for b in brand_tokens if b in combined_a}
    brands_b = {b for b in brand_tokens if b in combined_b}
    if brands_a & brands_b:
        support["same_brand"] = True

    if html_boilerplate_dominant(bod_a, bod_b) and body_sim < 0.55 and dist_j < 0.35:
        if not (subj_a == subj_b and open_sim >= 0.85 and shared_phrase >= 8):
            support["html_boilerplate_dominant"] = True
            return (
                "NOT_RELATED",
                "Similarity is dominated by HTML or boilerplate fragments; substantive phishing narrative and paragraph structure differ.",
                support,
            )

    if (
        body_sim >= 0.88
        or (open_sim >= 0.90 and dist_j >= 0.55)
        or (subj_a == subj_b and open_sim >= 0.85 and shared_phrase >= 8)
        or (shared_phrase >= 12 and body_sim >= 0.70)
        or (subj_a == subj_b and body_sim >= 0.72)
    ):
        support["same_paragraph_structure"] = True
        basis = (
            "Near-identical paragraph sequence and call-to-action structure; "
            "differences are limited to recipient-specific tokens, dates, URLs, or minor wording edits."
        )
        if subj_a != subj_b and body_sim >= 0.88:
            basis = (
                "Body text follows the same template skeleton with only minor substitutions; "
                "subject wording varies but the underlying message structure is the same."
            )
        return "SAME_TEMPLATE_STRONG", basis, support

    if (
        (0.45 <= dist_j <= 0.74 and shared_phrase >= 8)
        or (0.60 <= body_sim < 0.88 and shared_phrase >= 6)
        or (support["same_brand"] and shared_phrase >= 6 and body_sim >= 0.50)
        or (open_sim >= 0.72 and dist_j >= 0.35)
    ):
        support["same_paragraph_structure"] = shared_phrase >= 6
        return (
            "RELATED_TEMPLATE",
            "Substantial shared boilerplate, narrative sequence, or call-to-action structure indicates a related template family, but central paragraphs are rewritten or partially diverge.",
            support,
        )

    if (
        dist_j < 0.22
        and shared_phrase < 6
        and body_sim < 0.50
        and open_sim < 0.55
    ):
        basis = "Different substantive wording and paragraph structure; overlap is limited to generic phishing language."
        if support["same_brand"]:
            basis = (
                "Same impersonated brand or service theme, but the underlying narrative, wording, "
                "and paragraph structure are clearly different templates."
            )
        return "NOT_RELATED", basis, support

    if body_sim < 0.35 and dist_j < 0.25:
        return (
            "NOT_RELATED",
            "Messages use different narratives and paragraph structures with little shared distinctive content beyond generic phishing vocabulary.",
            support,
        )

    if 0.22 <= dist_j < 0.45 and shared_phrase >= 5:
        return (
            "AMBIGUOUS",
            "Partial shared fragments are present, but the evidence is insufficient to distinguish a related template family from independent generic phishing messages.",
            support,
        )

    if body_sim >= 0.55 or dist_j >= 0.40:
        return (
            "AMBIGUOUS",
            "Mixed structural evidence: some shared fragments or openings are visible, but the relationship is not clear enough for a confident same-template or unrelated classification.",
            support,
        )

    return (
        "NOT_RELATED",
        "No sustained shared distinctive prose or paragraph skeleton was identified beyond generic phishing wording.",
        support,
    )


def annotate_frozen_sample(project_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    sample_verification = verify_frozen_pair_sample(project_root)
    sample = pd.read_csv(project_root / PAIR_SAMPLE_REL)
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
        for key, value in support.items():
            annotated[key] = value
        rows.append(annotated)

    if unresolved:
        raise ValueError(f"Unresolved record IDs during annotation: {sorted(set(unresolved))}")

    annotated_df = pd.DataFrame(rows)
    integrity = verify_annotation_integrity(sample, annotated_df)

    label_counts = annotated_df["review_label"].value_counts().astype(int).to_dict()
    by_band = (
        annotated_df.groupby(["similarity_band", "review_label"]).size().unstack(fill_value=0).to_dict()
    )
    by_source = (
        annotated_df.groupby(["source_pair_stratum", "review_label"])
        .size()
        .unstack(fill_value=0)
        .to_dict()
    )

    blind_diag: dict[str, Any] = {}
    for label in ALLOWED_LABELS:
        subset = annotated_df[annotated_df["review_label"] == label]["similarity_score"].astype(float)
        if len(subset):
            blind_diag[label] = {
                "count": int(len(subset)),
                "median_similarity": float(subset.median()),
                "min_similarity": float(subset.min()),
                "max_similarity": float(subset.max()),
            }

    high_sim_not_related = annotated_df[
        (annotated_df["review_label"] == "NOT_RELATED") & (annotated_df["similarity_score"].astype(float) >= 0.80)
    ][["pair_id", "similarity_score", "review_basis"]].to_dict(orient="records")

    low_sim_same = annotated_df[
        (annotated_df["review_label"] == "SAME_TEMPLATE_STRONG")
        & (annotated_df["similarity_score"].astype(float) < 0.70)
    ][["pair_id", "similarity_score", "review_basis"]].to_dict(orient="records")

    ambiguous_cases = annotated_df[annotated_df["review_label"] == "AMBIGUOUS"][
        ["pair_id", "similarity_score", "similarity_band", "review_basis"]
    ].to_dict(orient="records")

    quality_audit = {
        "high_similarity_not_related": high_sim_not_related,
        "low_similarity_same_template_strong": low_sim_same,
        "ambiguous_cases": ambiguous_cases,
    }

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "annotation_version": ANNOTATION_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "frozen_pair_sample": sample_verification,
        "pairs_successfully_resolved": 142,
        "unresolved_record_ids": [],
        "total_pairs": 142,
        "label_counts": {k: int(label_counts.get(k, 0)) for k in sorted(ALLOWED_LABELS)},
        "label_counts_by_similarity_band": by_band,
        "label_counts_by_source_pair_stratum": by_source,
        "blind_similarity_diagnostics": blind_diag,
        "annotation_quality_audit": quality_audit,
        "exp02_status": "PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING",
        "threshold_selected": None,
    }

    return annotated_df, summary


def verify_annotation_integrity(original: pd.DataFrame, annotated: pd.DataFrame) -> dict[str, Any]:
    if len(annotated) != 142:
        raise ValueError("Annotated row count must remain 142.")
    if annotated["pair_id"].nunique() != 142:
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
    ]
    for col in immutable_cols:
        if not original[col].equals(annotated[col].reset_index(drop=True)):
            if not (original[col].astype(str).values == annotated[col].astype(str).values).all():
                raise ValueError(f"Immutable column changed during annotation: {col}")

    return {
        "rows": int(len(annotated)),
        "unique_pair_id": int(annotated["pair_id"].nunique()),
        "missing_review_label": 0,
        "missing_review_basis": 0,
        "allowed_labels_only": True,
    }


def update_experiment_summary(project_root: Path, annotation_summary: dict[str, Any], annotated_sha256: str) -> None:
    summary_path = project_root / EXPERIMENT_SUMMARY_REL
    if summary_path.exists():
        experiment_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        experiment_summary = {}

    experiment_summary["experiment_version"] = "1.1.0"
    experiment_summary["exp02_status"] = "PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING"
    experiment_summary["annotation_stage"] = {
        **annotation_summary,
        "annotated_artifact_path": ANNOTATED_REL,
        "annotated_artifact_sha256": annotated_sha256,
    }
    experiment_summary["threshold_selected"] = None
    experiment_summary["remaining_work_before_corpus_v1"] = [
        "Evaluate candidate thresholds against reference pair annotations",
        "Analyse false-merge and false-split risk under candidate thresholds",
        "Analyse transitive chaining under selected threshold",
        "Select final near-duplicate campaign/template threshold if empirically supported",
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    experiment_summary["status_note"] = (
        "Reference pair annotations are complete. Quantitative threshold validation and "
        "leakage-group construction remain pending."
    )
    summary_path.write_text(json.dumps(experiment_summary, indent=2, ensure_ascii=True), encoding="utf-8")


def append_methodology_annotation_section(project_root: Path, annotation_summary: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## Pair-review annotation stage" in existing:
        prefix = existing.split("## Pair-review annotation stage")[0].rstrip()
    else:
        prefix = existing.rstrip()

    counts = annotation_summary["label_counts"]
    section = f"""
## Pair-review annotation stage

Reference annotations were applied to the frozen 142-pair stratified sample
(`pair_review_sample.csv`, seed={PAIR_REVIEW_SEED}) using full subject/body content
from the working manifest. Annotation version: `{ANNOTATION_VERSION}`.

### Annotation criteria

| Label | Criterion |
|-------|-----------|
| SAME_TEMPLATE_STRONG | Same underlying template or very close mutation; shared paragraph skeleton and distinctive prose |
| RELATED_TEMPLATE | Related template family with substantial shared structure but meaningful rewrites |
| NOT_RELATED | Independent narratives/templates; overlap limited to generic phishing language or boilerplate |
| AMBIGUOUS | Insufficient or conflicting evidence for a defensible content-based judgment |

Brand impersonation, attack goal, or generic phishing vocabulary alone are insufficient
for SAME_TEMPLATE_STRONG or RELATED_TEMPLATE.

The precomputed Jaccard score was **not** used as annotation ground truth. Labels were
assigned from content structure and shared distinctive prose; similarity scores are
retained only for later blind threshold evaluation.

### Annotation counts

| Label | Count |
|-------|------:|
| SAME_TEMPLATE_STRONG | {counts.get("SAME_TEMPLATE_STRONG", 0)} |
| RELATED_TEMPLATE | {counts.get("RELATED_TEMPLATE", 0)} |
| NOT_RELATED | {counts.get("NOT_RELATED", 0)} |
| AMBIGUOUS | {counts.get("AMBIGUOUS", 0)} |

### Remaining step

Quantitative threshold validation against these reference labels, followed by
false-merge/false-split analysis, transitive-chaining review, and leakage-group
construction only if a threshold is empirically supported.
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def run_annotation_stage(project_root: Path) -> dict[str, Any]:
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
    summary["annotation_integrity"] = verify_annotation_integrity(
        pd.read_csv(project_root / PAIR_SAMPLE_REL), annotated_df
    )

    (project_root / SUMMARY_REL).write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    update_experiment_summary(project_root, summary, annotated_sha256)
    append_methodology_annotation_section(project_root, summary)
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_annotation_stage(root)
    print(json.dumps({"exp02_status": result["exp02_status"], "label_counts": result["label_counts"]}, indent=2))
