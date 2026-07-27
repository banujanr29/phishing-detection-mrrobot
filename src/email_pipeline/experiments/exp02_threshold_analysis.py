"""EXP_EMAIL_02 — threshold validation and negative-control design stage.

Evaluates retention of frozen reference annotations across candidate Jaccard thresholds.
Does not select a final threshold or construct leakage groups.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import (
    EXPERIMENT_ID,
    REPORT_DIR_REL,
    WORKING_MANIFEST_REL,
    generate_positive_candidate_pairs,
    select_provisional_positive_population,
    shared_features_summary,
    similarity_band,
    source_pair_label,
    verify_working_manifest,
    sha256_file,
)
from email_pipeline.preprocessing import (
    conservative_normalize,
    jaccard,
    preview_text,
    safe_text,
    word_shingles,
)

THRESHOLD_ANALYSIS_VERSION = "exp02_threshold_analysis_v1"
NEGATIVE_CONTROL_SEED = 43
NEGATIVE_CONTROL_TARGET = 120

PAIR_SAMPLE_REL = f"{REPORT_DIR_REL}/pair_review_sample.csv"
ANNOTATED_REL = f"{REPORT_DIR_REL}/pair_review_annotated_v1.csv"
NEGATIVE_CONTROL_REL = f"{REPORT_DIR_REL}/negative_control_pair_sample.csv"

EXPECTED_PAIR_SAMPLE_SHA256 = (
    "e7e7afdda15f17be06ca78d21dde7fa3bacbe059aa92860f774d5f67127cb097"
)
EXPECTED_ANNOTATED_SHA256 = (
    "c5b607e295dd0487776c7ddc1bb042802e110c4cd22b4cf7aae853d7e89b9af2"
)

STRICT_ANALYSIS_REL = f"{REPORT_DIR_REL}/strict_template_threshold_analysis.csv"
BROAD_ANALYSIS_REL = f"{REPORT_DIR_REL}/broad_leakage_threshold_analysis.csv"
LOW_SIM_ANALYSIS_REL = f"{REPORT_DIR_REL}/low_similarity_strong_pair_analysis.csv"
GRAPH_DIAG_REL = f"{REPORT_DIR_REL}/threshold_graph_diagnostics.csv"
THRESHOLD_SUMMARY_REL = f"{REPORT_DIR_REL}/threshold_analysis_summary.json"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"

CANDIDATE_THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
]

BRAND_TOKENS = {
    "netflix", "usaa", "zimbra", "cpanel", "microsoft", "paypal", "amazon", "apple",
    "dropbox", "docusign", "office365", "office 365", "bank", "absa", "nedbank",
}

GENERIC_PHISHING_FRAGMENTS = (
    "verify your account",
    "verify your",
    "update your payment",
    "click here",
    "account has been",
    "dear customer",
    "dear user",
    "security alert",
    "help desk",
    "password will expire",
    "account verification",
    "suspended",
    "de-activation",
    "deactivation",
)

HTML_TAG_RE = re.compile(r"<[^>]+>")


def canonical_pair_key(record_a: str, record_b: str) -> tuple[str, str]:
    return tuple(sorted((record_a, record_b)))


def verify_frozen_inputs(project_root: Path) -> dict[str, Any]:
    sample_path = project_root / PAIR_SAMPLE_REL
    annotated_path = project_root / ANNOTATED_REL

    sample = pd.read_csv(sample_path)
    annotated = pd.read_csv(annotated_path)
    sample_sha = sha256_file(sample_path)
    annotated_sha = sha256_file(annotated_path)

    if len(sample) != 142 or sample["pair_id"].nunique() != 142:
        raise ValueError("Frozen pair sample integrity failure.")
    if len(annotated) != 142 or annotated["pair_id"].nunique() != 142:
        raise ValueError("Frozen annotated sample integrity failure.")
    if sample_sha != EXPECTED_PAIR_SAMPLE_SHA256:
        raise ValueError(f"pair_review_sample SHA-256 mismatch: {sample_sha}")
    if annotated_sha != EXPECTED_ANNOTATED_SHA256:
        raise ValueError(f"pair_review_annotated_v1 SHA-256 mismatch: {annotated_sha}")

    label_counts = annotated["review_label"].value_counts().astype(int).to_dict()
    return {
        "pair_review_sample": {
            "path": PAIR_SAMPLE_REL,
            "rows": 142,
            "sha256": sample_sha,
        },
        "pair_review_annotated_v1": {
            "path": ANNOTATED_REL,
            "rows": 142,
            "sha256": annotated_sha,
        },
        "label_counts": {k: int(label_counts.get(k, 0)) for k in sorted(label_counts)},
        "not_related_count": int(label_counts.get("NOT_RELATED", 0)),
    }


def load_scorable_annotations(project_root: Path) -> pd.DataFrame:
    annotated = pd.read_csv(project_root / ANNOTATED_REL)
    return annotated[annotated["review_label"] != "AMBIGUOUS"].copy()


def strict_template_threshold_analysis(annotated: pd.DataFrame) -> pd.DataFrame:
    strong = annotated[annotated["review_label"] == "SAME_TEMPLATE_STRONG"].copy()
    total = len(strong)
    rows: list[dict[str, Any]] = []
    for threshold in CANDIDATE_THRESHOLDS:
        retained = strong[strong["similarity_score"].astype(float) >= threshold]
        missed = strong[strong["similarity_score"].astype(float) < threshold]
        retained_n = int(len(retained))
        missed_n = int(len(missed))
        rows.append(
            {
                "threshold": threshold,
                "same_template_strong_total": total,
                "same_template_strong_retained": retained_n,
                "same_template_strong_missed": missed_n,
                "retention_recall": round(retained_n / total, 6) if total else None,
                "false_split_count": missed_n,
                "false_split_rate": round(missed_n / total, 6) if total else None,
            }
        )
    return pd.DataFrame(rows)


def broad_leakage_threshold_analysis(annotated: pd.DataFrame) -> pd.DataFrame:
    strong = annotated[annotated["review_label"] == "SAME_TEMPLATE_STRONG"]
    related = annotated[annotated["review_label"] == "RELATED_TEMPLATE"]
    combined = annotated[annotated["review_label"].isin(["SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE"])]

    rows: list[dict[str, Any]] = []
    for threshold in CANDIDATE_THRESHOLDS:
        sim = lambda df: df["similarity_score"].astype(float) >= threshold
        strong_retained = int(sim(strong).sum())
        strong_missed = int(len(strong) - strong_retained)
        related_retained = int(sim(related).sum())
        related_missed = int(len(related) - related_retained)
        combined_retained = int(sim(combined).sum())
        combined_missed = int(len(combined) - combined_retained)
        rows.append(
            {
                "threshold": threshold,
                "same_template_strong_total": int(len(strong)),
                "same_template_strong_retained": strong_retained,
                "same_template_strong_missed": strong_missed,
                "related_template_total": int(len(related)),
                "related_template_retained": related_retained,
                "related_template_missed": related_missed,
                "combined_strong_related_total": int(len(combined)),
                "combined_retained": combined_retained,
                "combined_missed": combined_missed,
                "combined_retention_recall": round(combined_retained / len(combined), 6) if len(combined) else None,
            }
        )
    return pd.DataFrame(rows)


def _detect_brands(text: str) -> set[str]:
    return {token for token in BRAND_TOKENS if token in text}


def _strip_html(text: str) -> str:
    return HTML_TAG_RE.sub(" ", text)


def _core_text(subject: object, body: object) -> tuple[str, str]:
    subj = conservative_normalize(_strip_html(safe_text(subject)))
    bod = conservative_normalize(_strip_html(safe_text(body)))
    return subj, bod


def categorize_low_similarity_causes(
    row: pd.Series,
    lookup: pd.DataFrame,
) -> tuple[list[str], str]:
    causes: list[str] = []
    rec_a = row["record_a_id"]
    rec_b = row["record_b_id"]
    ra = lookup.loc[rec_a]
    rb = lookup.loc[rec_b]
    subj_a, bod_a = _core_text(ra["subject_original"], ra["body_original"])
    subj_b, bod_b = _core_text(rb["subject_original"], rb["body_original"])

    if subj_a != subj_b:
        causes.append("SUBJECT_REWRITE")
    else:
        if bool(row.get("same_subject_pattern", False)):
            pass

    combined_a = f"{subj_a}\n{bod_a}"
    combined_b = f"{subj_b}\n{bod_b}"
    brands_a = _detect_brands(combined_a)
    brands_b = _detect_brands(combined_b)
    if brands_a & brands_b and subj_a != subj_b:
        causes.append("RECIPIENT_OR_URL_SUBSTITUTION")

    if ("http" in bod_a or "<" in safe_text(ra["body_original"])) or (
        "http" in bod_b or "<" in safe_text(rb["body_original"])
    ):
        if SequenceMatcher(None, bod_a[:200], bod_b[:200]).ratio() >= 0.75:
            causes.append("HTML_TEXT_VARIATION")

    len_a = len(bod_a.split())
    len_b = len(bod_b.split())
    if abs(len_a - len_b) >= 12:
        causes.append("PARAGRAPH_ADDITION_REMOVAL")

    sh_a = word_shingles(combined_a)
    sh_b = word_shingles(combined_b)
    if sh_a and sh_b:
        overlap_ratio = len(sh_a & sh_b) / max(1, min(len(sh_a), len(sh_b)))
        if overlap_ratio >= 0.45 and float(row["similarity_score"]) < 0.55:
            causes.append("TOKENIZATION_SENSITIVITY")

    if max(len(combined_a), len(combined_b)) < 220:
        causes.append("SHORT_TEMPLATE")

    if any(tok in combined_a and tok in combined_b for tok in ("@", "http", "click")):
        if float(row["similarity_score"]) < 0.55:
            causes.append("OBFUSCATION")

    open_sim = SequenceMatcher(None, bod_a[:180], bod_b[:180]).ratio()
    body_sim = SequenceMatcher(None, bod_a, bod_b).ratio()
    if open_sim >= 0.80 and float(row["similarity_score"]) < 0.65:
        causes.append("STRUCTURAL_SIMILARITY_NOT_CAPTURED")

    if not causes:
        causes.append("OTHER")

    notes = []
    if subj_a != subj_b:
        notes.append("subjects differ under normalization")
    if brands_a & brands_b:
        notes.append(f"shared brand tokens: {', '.join(sorted(brands_a & brands_b))}")
    notes.append(f"opening body similarity={open_sim:.3f}; full body similarity={body_sim:.3f}")
    return causes, "; ".join(notes)


def analyze_low_similarity_strong_pairs(
    project_root: Path,
    annotated: pd.DataFrame,
) -> pd.DataFrame:
    lookup = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False).set_index(
        "email_id", drop=False
    )
    strong = annotated[annotated["review_label"] == "SAME_TEMPLATE_STRONG"].copy()
    low = strong[strong["similarity_score"].astype(float) < 0.70].copy()

    rows: list[dict[str, Any]] = []
    for _, row in low.iterrows():
        causes, notes = categorize_low_similarity_causes(row, lookup)
        rows.append(
            {
                "pair_id": row["pair_id"],
                "record_a_id": row["record_a_id"],
                "record_b_id": row["record_b_id"],
                "similarity_score": float(row["similarity_score"]),
                "similarity_band": row["similarity_band"],
                "review_basis": row["review_basis"],
                "cause_categories": "|".join(causes),
                "analysis_notes": notes,
            }
        )
    return pd.DataFrame(rows)


def connected_component_stats(edges: list[tuple[str, str]]) -> dict[str, int]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    nodes: set[str] = set()
    for a, b in edges:
        nodes.add(a)
        nodes.add(b)
        union(a, b)

    if not nodes:
        return {
            "edge_count": 0,
            "nodes_participating_in_edges": 0,
            "connected_component_count": 0,
            "largest_component_size": 0,
            "singleton_component_count": 0,
        }

    comp_sizes: Counter[int] = Counter()
    for node in nodes:
        root = find(node)
        comp_sizes[root] += 1

    sizes = list(comp_sizes.values())
    return {
        "edge_count": len(edges),
        "nodes_participating_in_edges": len(nodes),
        "connected_component_count": len(sizes),
        "largest_component_size": max(sizes),
        "singleton_component_count": sum(1 for s in sizes if s == 1),
    }


def threshold_graph_diagnostics(candidate_pairs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for threshold in CANDIDATE_THRESHOLDS:
        subset = candidate_pairs[candidate_pairs["jaccard_similarity"].astype(float) >= threshold]
        edges = [
            (str(row["email_id_a"]), str(row["email_id_b"]))
            for _, row in subset.iterrows()
        ]
        stats = connected_component_stats(edges)
        rows.append({"threshold": threshold, **stats})
    return pd.DataFrame(rows)


def _pair_row_from_indices(
    positives: pd.DataFrame,
    idx_a: int,
    idx_b: int,
    sim: float,
    *,
    scope: str,
    stratum: str,
) -> dict[str, Any]:
    row_a = positives.loc[idx_a]
    row_b = positives.loc[idx_b]
    pseudo = pd.Series(
        {
            "jaccard_similarity": sim,
            "subject_preview_a": preview_text(row_a["subject_original"], 120),
            "subject_preview_b": preview_text(row_b["subject_original"], 120),
            "body_preview_a": preview_text(row_a["body_original"], 240),
            "body_preview_b": preview_text(row_b["body_original"], 240),
        }
    )
    return {
        "pair_id": f"{scope}:{row_a['email_id']}::{row_b['email_id']}",
        "record_a_id": row_a["email_id"],
        "record_b_id": row_b["email_id"],
        "source_a": row_a["source_dataset"],
        "source_b": row_b["source_dataset"],
        "similarity_score": round(sim, 6),
        "subject_a": pseudo["subject_preview_a"],
        "subject_b": pseudo["subject_preview_b"],
        "body_preview_a": pseudo["body_preview_a"],
        "body_preview_b": pseudo["body_preview_b"],
        "shared_features_summary": shared_features_summary(pseudo),
        "similarity_band": similarity_band(sim),
        "source_pair_stratum": source_pair_label(
            str(row_a["source_dataset"]), str(row_b["source_dataset"])
        ),
        "negative_control_stratum": stratum,
        "pair_role": "false_merge_probe",
        "review_label": "",
        "review_basis": "",
    }


def _brand_map(positives: pd.DataFrame) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = defaultdict(list)
    for idx, row in positives.iterrows():
        text = conservative_normalize(
            safe_text(row["subject_original"]) + "\n" + safe_text(row["body_original"])
        )
        brands = _detect_brands(text)
        for brand in brands:
            mapping[brand].append(idx)
    return mapping


def _generic_fragment_overlap(text_a: str, text_b: str) -> int:
    combined_a = conservative_normalize(text_a)
    combined_b = conservative_normalize(text_b)
    return sum(1 for frag in GENERIC_PHISHING_FRAGMENTS if frag in combined_a and frag in combined_b)


def build_negative_control_sample(
    project_root: Path,
    positives: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    original_keys: set[tuple[str, str]],
) -> pd.DataFrame:
    from email_pipeline.preprocessing import build_near_dup_shingle_map

    shingle_map, _ = build_near_dup_shingle_map(positives)
    idx_list = positives.index.tolist()
    id_to_idx = {positives.loc[i, "email_id"]: i for i in idx_list}
    rng = np.random.default_rng(NEGATIVE_CONTROL_SEED)

    existing_keys = set(original_keys)
    selected_rows: list[dict[str, Any]] = []

    def try_add(row: dict[str, Any]) -> bool:
        key = canonical_pair_key(row["record_a_id"], row["record_b_id"])
        if key in existing_keys:
            return False
        existing_keys.add(key)
        selected_rows.append(row)
        return True

    per_stratum_target = {
        "lower_boundary_probe": 22,
        "same_brand_probe": 20,
        "boilerplate_probe": 20,
        "generic_security_probe": 18,
        "relaxed_blocking_probe": 20,
        "below_threshold_random_probe": 22,
    }

    candidate_df = candidate_pairs.copy()
    candidate_df["pair_key"] = candidate_df.apply(
        lambda r: canonical_pair_key(str(r["email_id_a"]), str(r["email_id_b"])), axis=1
    )

    lower_pool = candidate_df[
        (candidate_df["jaccard_similarity"].astype(float) >= 0.30)
        & (candidate_df["jaccard_similarity"].astype(float) <= 0.40)
    ]
    lower_pool = lower_pool[~lower_pool["pair_key"].isin(existing_keys)]
    if len(lower_pool):
        pick = lower_pool.sample(
            n=min(per_stratum_target["lower_boundary_probe"], len(lower_pool)),
            random_state=NEGATIVE_CONTROL_SEED,
        )
        for _, row in pick.iterrows():
            try_add(
                _pair_row_from_indices(
                    positives,
                    id_to_idx[row["email_id_a"]],
                    id_to_idx[row["email_id_b"]],
                    float(row["jaccard_similarity"]),
                    scope="negative_control_candidate",
                    stratum="lower_boundary_probe",
                )
            )

    brand_map = _brand_map(positives)
    brand_pairs: list[tuple[int, int, float, str]] = []
    for brand, idxs in brand_map.items():
        if len(idxs) < 2:
            continue
        sample_idxs = idxs if len(idxs) <= 40 else list(rng.choice(idxs, size=40, replace=False))
        for i in range(len(sample_idxs)):
            for j in range(i + 1, len(sample_idxs)):
                a, b = sample_idxs[i], sample_idxs[j]
                sim = jaccard(shingle_map[a], shingle_map[b])
                if 0.15 <= sim <= 0.62:
                    brand_pairs.append((a, b, sim, brand))
    rng.shuffle(brand_pairs)
    for a, b, sim, _brand in brand_pairs:
        if sum(1 for r in selected_rows if r["negative_control_stratum"] == "same_brand_probe") >= per_stratum_target["same_brand_probe"]:
            break
        try_add(
            _pair_row_from_indices(
                positives, a, b, sim,
                scope="negative_control_candidate",
                stratum="same_brand_probe",
            )
        )

    boilerplate_pairs: list[tuple[int, int, float]] = []
    for _ in range(8000):
        a, b = rng.choice(idx_list, size=2, replace=False)
        if positives.loc[a, "source_dataset"] != positives.loc[b, "source_dataset"]:
            continue
        text_a = safe_text(positives.loc[a, "subject_original"]) + "\n" + safe_text(positives.loc[a, "body_original"])
        text_b = safe_text(positives.loc[b, "subject_original"]) + "\n" + safe_text(positives.loc[b, "body_original"])
        overlap = _generic_fragment_overlap(text_a, text_b)
        if overlap < 2:
            continue
        sim = jaccard(shingle_map[a], shingle_map[b])
        if 0.12 <= sim <= 0.48:
            boilerplate_pairs.append((a, b, sim))
    rng.shuffle(boilerplate_pairs)
    for a, b, sim in boilerplate_pairs:
        if sum(1 for r in selected_rows if r["negative_control_stratum"] == "boilerplate_probe") >= per_stratum_target["boilerplate_probe"]:
            break
        try_add(
            _pair_row_from_indices(
                positives, a, b, sim,
                scope="negative_control_candidate",
                stratum="boilerplate_probe",
            )
        )

    security_pairs: list[tuple[int, int, float]] = []
    security_idxs = [
        idx
        for idx in idx_list
        if any(
            frag in conservative_normalize(
                safe_text(positives.loc[idx, "subject_original"])
                + "\n"
                + safe_text(positives.loc[idx, "body_original"])
            )
            for frag in ("verify", "account", "security", "password", "suspended")
        )
    ]
    for _ in range(6000):
        if len(security_idxs) < 2:
            break
        a, b = rng.choice(security_idxs, size=2, replace=False)
        sim = jaccard(shingle_map[a], shingle_map[b])
        if 0.10 <= sim <= 0.42:
            security_pairs.append((a, b, sim))
    rng.shuffle(security_pairs)
    for a, b, sim in security_pairs:
        if sum(1 for r in selected_rows if r["negative_control_stratum"] == "generic_security_probe") >= per_stratum_target["generic_security_probe"]:
            break
        try_add(
            _pair_row_from_indices(
                positives, a, b, sim,
                scope="negative_control_candidate",
                stratum="generic_security_probe",
            )
        )

    from collections import Counter as Ctr
    from collections import defaultdict as dd

    df_count: Ctr[str] = Ctr()
    selected_sh: dict[int, list[str]] = {}
    for idx in idx_list:
        from email_pipeline.preprocessing import select_blocking_shingles

        shingles = select_blocking_shingles(shingle_map[idx], max_shingles=48)
        selected_sh[idx] = shingles
        for sh in set(shingles):
            df_count[sh] += 1
    rare = {sh for sh, c in df_count.items() if 1 < c <= 16}
    posting: dd[str, list[int]] = dd(list)
    for idx, shingles in selected_sh.items():
        for sh in set(shingles):
            if sh in rare:
                posting[sh].append(idx)
    relaxed_pairs: list[tuple[int, int, float]] = []
    seen_relaxed: set[tuple[int, int]] = set()
    for idxs in posting.values():
        uniq = sorted(set(idxs))
        if len(uniq) < 2 or len(uniq) > 24:
            continue
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                a, b = uniq[i], uniq[j]
                if positives.loc[a, "source_dataset"] != positives.loc[b, "source_dataset"]:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in seen_relaxed:
                    continue
                seen_relaxed.add(key)
                sim = jaccard(shingle_map[a], shingle_map[b])
                if 0.18 <= sim <= 0.38:
                    relaxed_pairs.append((a, b, sim))
    rng.shuffle(relaxed_pairs)
    for a, b, sim in relaxed_pairs:
        if sum(1 for r in selected_rows if r["negative_control_stratum"] == "relaxed_blocking_probe") >= per_stratum_target["relaxed_blocking_probe"]:
            break
        try_add(
            _pair_row_from_indices(
                positives, a, b, sim,
                scope="negative_control_candidate",
                stratum="relaxed_blocking_probe",
            )
        )

    below_pairs: list[tuple[int, int, float]] = []
    for _ in range(12000):
        a, b = rng.choice(idx_list, size=2, replace=False)
        if positives.loc[a, "source_dataset"] != positives.loc[b, "source_dataset"]:
            continue
        sim = jaccard(shingle_map[a], shingle_map[b])
        if 0.08 <= sim < 0.30:
            below_pairs.append((a, b, sim))
    rng.shuffle(below_pairs)
    for a, b, sim in below_pairs:
        if sum(1 for r in selected_rows if r["negative_control_stratum"] == "below_threshold_random_probe") >= per_stratum_target["below_threshold_random_probe"]:
            break
        try_add(
            _pair_row_from_indices(
                positives, a, b, sim,
                scope="negative_control_candidate",
                stratum="below_threshold_random_probe",
            )
        )

    if len(selected_rows) > NEGATIVE_CONTROL_TARGET:
        selected_rows = list(
            pd.DataFrame(selected_rows)
            .groupby("negative_control_stratum", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), max(8, NEGATIVE_CONTROL_TARGET // 6)), random_state=NEGATIVE_CONTROL_SEED))
            .reset_index(drop=True)
            .to_dict("records")
        )

    return pd.DataFrame(selected_rows)


def assess_jaccard_adequacy(
    strict_df: pd.DataFrame,
    low_sim_df: pd.DataFrame,
) -> dict[str, Any]:
    row_70 = strict_df[strict_df["threshold"] == 0.70].iloc[0]
    row_60 = strict_df[strict_df["threshold"] == 0.60].iloc[0]
    row_50 = strict_df[strict_df["threshold"] == 0.50].iloc[0]
    cause_counts = Counter()
    for cats in low_sim_df["cause_categories"].fillna(""):
        for cat in str(cats).split("|"):
            if cat:
                cause_counts[cat] += 1

    return {
        "assessment": (
            "Word-5-gram Jaccard on conservative-normalized subject+body is useful for ranking "
            "many same-template pairs, but it under-recalls content-identified strong templates at "
            "moderate thresholds. Low scores persist because of subject rewrites, tokenization "
            "sensitivity to URL/recipient substitutions, HTML/plain-text variation, and structural "
            "similarity not fully captured by 5-gram shingle overlap."
        ),
        "option_a_lower_threshold_may_retain_strong_templates": True,
        "option_a_evidence": {
            "retention_at_0.70": float(row_70["retention_recall"]),
            "retention_at_0.60": float(row_60["retention_recall"]),
            "retention_at_0.50": float(row_50["retention_recall"]),
            "low_similarity_strong_pair_count_below_0.70": int(len(low_sim_df)),
        },
        "option_b_lowering_threshold_creates_unknown_false_merge_risk": True,
        "option_b_reason": "No NOT_RELATED reference labels are available; false-merge rate cannot be estimated from the frozen 142-pair sample.",
        "option_c_second_signal_may_be_needed": True,
        "option_c_reason": (
            "Cause analysis shows STRUCTURAL_SIMILARITY_NOT_CAPTURED and TOKENIZATION_SENSITIVITY "
            "across many low-Jaccard SAME_TEMPLATE_STRONG pairs."
        ),
        "option_d_blocking_may_miss_related_pairs": True,
        "option_d_reason": (
            "EXP02 threshold analysis is limited to the 600 blocking-generated candidate pairs among "
            "1,493 positives; unrelated candidate-generation recall audit may still be required."
        ),
        "low_similarity_cause_counts": dict(cause_counts),
    }


def append_methodology_threshold_section(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## Threshold validation stage" in existing:
        prefix = existing.split("## Threshold validation stage")[0].rstrip()
    else:
        prefix = existing.rstrip()

    strict = summary["strict_template_retention"]["at_threshold_0.70"]
    neg = summary["negative_reference_evidence"]
    not_related_n = summary["annotation_distribution"].get("NOT_RELATED", 0)
    section = f"""
## Threshold validation stage

Threshold analysis version: `{THRESHOLD_ANALYSIS_VERSION}`.

Frozen reference annotations (`pair_review_annotated_v1.csv`, SHA-256 `{summary['frozen_annotation']['sha256']}`) were evaluated at descriptive candidate thresholds only. **No final campaign/leakage threshold was selected.**

### Reference-set limitation

The frozen 142-pair reference sample contains **{not_related_n} NOT_RELATED** labels. Binary specificity / false-merge metrics are therefore **not interpretable** from this sample alone. This absence of negative reference evidence is treated as an experimental finding, not corrected by relabelling.

### Strict same-template retention (Target A)

Positive reference: `SAME_TEMPLATE_STRONG` only (`AMBIGUOUS` excluded from scoring).

At threshold 0.70: retained {strict['same_template_strong_retained']} / {strict['same_template_strong_total']} ({strict['retention_recall']:.1%}); false-split rate {strict['false_split_rate']:.1%}.

At threshold 0.60: retention {summary['strict_template_retention']['at_threshold_0.60']['retention_recall']:.1%}.

### Broad leakage retention (Target B)

Positive reference: `SAME_TEMPLATE_STRONG` + `RELATED_TEMPLATE`.

At threshold 0.70: combined retention {summary['broad_leakage_retention']['at_threshold_0.70']['combined_retention_recall']:.1%}.

### Jaccard adequacy

{summary['jaccard_adequacy_assessment']['assessment']}

### Candidate-generation scope

Analysis applies to the **600 blocking-generated candidate pairs** among 1,493 provisional positives. It does not prove recall of all related pairs in the full positive universe.

### Negative-reference evidence

Status: **{neg['status']}**.

{neg['note']}

### Negative-control sample

If prepared: `{NEGATIVE_CONTROL_REL}` (seed={NEGATIVE_CONTROL_SEED}). Pairs are **false-merge probes**, not negative ground truth. Content review remains pending.

### Remaining step

Complete negative-control content review, then re-evaluate candidate thresholds with both positive and negative reference evidence before selecting a final leakage-group threshold.
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def update_experiment_summary(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / EXPERIMENT_SUMMARY_REL
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    experiment["experiment_version"] = "1.2.0"
    experiment["exp02_status"] = summary["exp02_status"]
    experiment["threshold_selected"] = None
    experiment["threshold_analysis_stage"] = summary
    experiment["status_note"] = summary["status_note"]
    experiment["remaining_work_before_corpus_v1"] = [
        "Complete negative-control pair content review",
        "Re-evaluate candidate thresholds with positive and negative reference evidence",
        "Analyse false-merge and false-split risk under supported thresholds",
        "Analyse transitive chaining under selected threshold",
        "Select final near-duplicate campaign/template threshold only if empirically supported",
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    path.write_text(json.dumps(experiment, indent=2, ensure_ascii=True), encoding="utf-8")


def run_threshold_analysis_stage(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    frozen = verify_frozen_inputs(project_root)
    verify_working_manifest(project_root)
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    positives = select_provisional_positive_population(manifest)
    candidate_pairs = generate_positive_candidate_pairs(positives)

    annotated_all = pd.read_csv(project_root / ANNOTATED_REL)
    scorable = load_scorable_annotations(project_root)

    strict_df = strict_template_threshold_analysis(scorable)
    broad_df = broad_leakage_threshold_analysis(scorable)
    low_sim_df = analyze_low_similarity_strong_pairs(project_root, annotated_all)
    graph_df = threshold_graph_diagnostics(candidate_pairs)

    strict_df.to_csv(project_root / STRICT_ANALYSIS_REL, index=False)
    broad_df.to_csv(project_root / BROAD_ANALYSIS_REL, index=False)
    low_sim_df.to_csv(project_root / LOW_SIM_ANALYSIS_REL, index=False)
    graph_df.to_csv(project_root / GRAPH_DIAG_REL, index=False)

    original = pd.read_csv(project_root / PAIR_SAMPLE_REL)
    original_keys = {
        canonical_pair_key(str(r["record_a_id"]), str(r["record_b_id"]))
        for _, r in original.iterrows()
    }

    negative_path = project_root / NEGATIVE_CONTROL_REL
    expected_neg_sha = "b1f2ac9237e9e2413a3f010074b58ced413b2afdaec1fdedc389f27ac7a20b58"
    if negative_path.exists() and sha256_file(negative_path) == expected_neg_sha:
        negative_control = pd.read_csv(negative_path)
        negative_sha = expected_neg_sha
    else:
        negative_control = build_negative_control_sample(
            project_root, positives, candidate_pairs, original_keys
        )
        negative_control.to_csv(negative_path, index=False)
        negative_sha = sha256_file(negative_path)

    neg_keys = {
        canonical_pair_key(str(r["record_a_id"]), str(r["record_b_id"]))
        for _, r in negative_control.iterrows()
    }
    overlap = len(original_keys & neg_keys)

    jaccard_assessment = assess_jaccard_adequacy(strict_df, low_sim_df)

    not_related_count = int(frozen["not_related_count"])
    negative_status = "INSUFFICIENT" if not_related_count == 0 else "PARTIAL"
    exp02_status = "NEGATIVE_CONTROL_REVIEW_REQUIRED" if not_related_count == 0 else "THRESHOLD_VALIDATED"

    strict_at = {float(r["threshold"]): r for _, r in strict_df.iterrows()}
    broad_at = {float(r["threshold"]): r for _, r in broad_df.iterrows()}

    summary: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "threshold_analysis_version": THRESHOLD_ANALYSIS_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "frozen_annotation": frozen["pair_review_annotated_v1"],
        "annotation_distribution": frozen["label_counts"],
        "scorable_pair_count_excluding_ambiguous": int(len(scorable)),
        "candidate_thresholds_evaluated": CANDIDATE_THRESHOLDS,
        "strict_template_retention": {
            "table_path": STRICT_ANALYSIS_REL,
            "at_threshold_0.70": {
                k: strict_at[0.70][k]
                for k in (
                    "same_template_strong_total",
                    "same_template_strong_retained",
                    "same_template_strong_missed",
                    "retention_recall",
                    "false_split_count",
                    "false_split_rate",
                )
            },
            "at_threshold_0.60": {
                k: strict_at[0.60][k]
                for k in (
                    "same_template_strong_total",
                    "same_template_strong_retained",
                    "same_template_strong_missed",
                    "retention_recall",
                    "false_split_count",
                    "false_split_rate",
                )
            },
        },
        "broad_leakage_retention": {
            "table_path": BROAD_ANALYSIS_REL,
            "at_threshold_0.70": {
                k: broad_at[0.70][k]
                for k in (
                    "same_template_strong_retained",
                    "same_template_strong_missed",
                    "related_template_retained",
                    "related_template_missed",
                    "combined_retained",
                    "combined_missed",
                    "combined_retention_recall",
                )
            },
        },
        "low_similarity_strong_pair_analysis": {
            "table_path": LOW_SIM_ANALYSIS_REL,
            "pair_count_below_0.70": int(len(low_sim_df)),
            "min_similarity": float(low_sim_df["similarity_score"].min()) if len(low_sim_df) else None,
        },
        "jaccard_adequacy_assessment": jaccard_assessment,
        "candidate_generation_limitation": {
            "positive_universe_size": int(len(positives)),
            "blocking_candidate_pair_count": int(len(candidate_pairs)),
            "note": (
                "Threshold diagnostics apply only to blocking-generated candidate pairs. "
                "They do not establish recall of all template-related pairs in the full positive universe."
            ),
            "additional_recall_audit_recommended": True,
        },
        "negative_reference_evidence": {
            "not_related_label_count": not_related_count,
            "status": negative_status,
            "false_merge_rate_estimable": False,
            "note": (
                "With zero NOT_RELATED reference labels, false-merge rate, precision, specificity, "
                "and F1 cannot be interpreted from the frozen 142-pair sample."
            ),
        },
        "threshold_graph_diagnostics": {
            "table_path": GRAPH_DIAG_REL,
            "note": "Descriptive connected-component statistics on candidate-pair edges only; no leakage groups assigned.",
        },
        "negative_control_sample": {
            "path": NEGATIVE_CONTROL_REL,
            "rows": int(len(negative_control)),
            "sha256": negative_sha,
            "sampling_seed": NEGATIVE_CONTROL_SEED,
            "overlap_with_original_sample": overlap,
            "stratum_distribution": negative_control["negative_control_stratum"].value_counts().astype(int).to_dict(),
            "similarity_score_summary": {
                "min": float(negative_control["similarity_score"].min()) if len(negative_control) else None,
                "median": float(negative_control["similarity_score"].median()) if len(negative_control) else None,
                "max": float(negative_control["similarity_score"].max()) if len(negative_control) else None,
            },
            "review_labels_populated": False,
        },
        "final_threshold_selected": False,
        "exp02_status": exp02_status,
        "status_note": (
            "Positive-pair retention and false-split risk were quantified from frozen reference "
            "annotations. Negative-reference evidence remains insufficient; negative-control probes "
            "were prepared for independent content review."
        ),
    }

    (project_root / THRESHOLD_SUMMARY_REL).write_text(
        json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    append_methodology_threshold_section(project_root, summary)
    update_experiment_summary(project_root, summary)
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_threshold_analysis_stage(root)
    print(json.dumps({"exp02_status": result["exp02_status"], "negative_control_rows": result["negative_control_sample"]["rows"]}, indent=2))
