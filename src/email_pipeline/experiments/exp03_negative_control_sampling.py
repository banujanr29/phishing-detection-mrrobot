"""EXP_EMAIL_03 — negative-class false-merge probe sample construction."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from difflib import SequenceMatcher

from email_pipeline.experiments.exp03_negative_leakage import (
    REPORT_DIR_REL,
    generate_negative_candidate_pairs,
    select_provisional_negative_population,
    similarity_band,
    source_pair_label,
    subtype_pair_label,
    verify_inputs,
)
from email_pipeline.preprocessing import (
    build_near_dup_shingle_map,
    conservative_normalize,
    jaccard,
    safe_text,
    sha256_file,
)

NEGATIVE_CONTROL_SEED = 45
NEGATIVE_CONTROL_TARGET = 130
CONTROL_SAMPLE_REL = f"{REPORT_DIR_REL}/negative_control_pair_sample.csv"
ORIGINAL_SAMPLE_REL = f"{REPORT_DIR_REL}/negative_pair_review_sample.csv"
DOCUMENTED_PRIOR_REVIEW_SAMPLE_SHA256 = (
    "2d8c110c57ad8ba2b95d08196cfbcf8a77b23768fc141cf6eb723d738265ca5d"
)
ACTUAL_REVIEW_SAMPLE_SHA256 = (
    "af25a67209257f196004f8ce30a362ed7fe81c42469ffac519eae0e16a2b9d24"
)

GENERIC_EMAIL_FRAGMENTS = (
    "unsubscribe",
    "confidentiality notice",
    "intended recipient",
    "click here",
    "privacy policy",
    "mailing list",
    "do not reply",
    "automatically generated",
    "legal disclaimer",
    "all rights reserved",
    "copyright",
    "reply above this line",
    "sent from",
)

THEME_MARKERS = {
    "security_account": ("verify", "account", "security", "password", "suspended", "login"),
    "delivery_notification": ("delivery", "shipped", "tracking", "order status", "postage"),
    "newsletter_mailing": ("newsletter", "subscription", "mailing list", "list membership"),
    "advertisement": ("sale", "discount", "offer", "buy now", "limited time", "promotion"),
}

PER_STRATUM_TARGET = {
    "lower_boundary_probe": 22,
    "same_source_hard_negative": 18,
    "same_subtype_ham_ham": 14,
    "same_subtype_spam_spam": 14,
    "boilerplate_probe": 12,
    "same_theme_different_template": 16,
    "cross_source_probe": 6,
    "ham_spam_conflict_probe": 4,
    "relaxed_blocking_probe": 14,
    "below_threshold_probe": 12,
    "enron_ham_workplace_probe": 12,
}


def canonical_pair_key(record_a: str, record_b: str) -> tuple[str, str]:
    return tuple(sorted((str(record_a), str(record_b))))


def load_excluded_pair_keys(project_root: Path) -> set[tuple[str, str]]:
    original = pd.read_csv(project_root / ORIGINAL_SAMPLE_REL)
    keys = {
        canonical_pair_key(row["email_id_a"], row["email_id_b"])
        for _, row in original.iterrows()
    }
    return keys


def _has_template_identity(text_a: str, text_b: str) -> bool:
    combined_a = conservative_normalize(text_a)
    combined_b = conservative_normalize(text_b)
    markers = (
        "mailing list memberships reminder",
        "start date :",
        "hourahead hour :",
        "this message was created automatically by mail delivery software",
        "size does matter",
        "your order in processing",
    )
    return any(m in combined_a and m in combined_b for m in markers)


def _subjects_differ(negatives: pd.DataFrame, a: int, b: int) -> bool:
    subj_a = conservative_normalize(safe_text(negatives.loc[a, "subject_original"]))
    subj_b = conservative_normalize(safe_text(negatives.loc[b, "subject_original"]))
    return not subj_a or not subj_b or subj_a != subj_b


def _quick_body_similarity(negatives: pd.DataFrame, a: int, b: int, max_len: int = 900) -> float:
    bod_a = conservative_normalize(safe_text(negatives.loc[a, "body_original"]))[:max_len]
    bod_b = conservative_normalize(safe_text(negatives.loc[b, "body_original"]))[:max_len]
    if not bod_a and not bod_b:
        return 1.0
    if not bod_a or not bod_b:
        return 0.0
    return SequenceMatcher(None, bod_a, bod_b).ratio()


def _is_hard_negative_candidate(negatives: pd.DataFrame, a: int, b: int) -> bool:
    if not _subjects_differ(negatives, a, b):
        return False
    text_a = safe_text(negatives.loc[a, "subject_original"]) + "\n" + safe_text(
        negatives.loc[a, "body_original"]
    )
    text_b = safe_text(negatives.loc[b, "subject_original"]) + "\n" + safe_text(
        negatives.loc[b, "body_original"]
    )
    if _has_template_identity(text_a, text_b):
        return False
    body_sim = _quick_body_similarity(negatives, a, b)
    return body_sim < 0.38


def _generic_fragment_overlap(text_a: str, text_b: str) -> int:
    combined_a = conservative_normalize(text_a)
    combined_b = conservative_normalize(text_b)
    return sum(1 for frag in GENERIC_EMAIL_FRAGMENTS if frag in combined_a and frag in combined_b)


def _theme_overlap(text_a: str, text_b: str) -> set[str]:
    combined_a = conservative_normalize(text_a)
    combined_b = conservative_normalize(text_b)
    themes: set[str] = set()
    for theme, markers in THEME_MARKERS.items():
        if any(m in combined_a for m in markers) and any(m in combined_b for m in markers):
            themes.add(theme)
    return themes


def _pair_row(
    negatives: pd.DataFrame,
    idx_a: int,
    idx_b: int,
    sim: float,
    stratum: str,
) -> dict[str, Any]:
    row_a = negatives.loc[idx_a]
    row_b = negatives.loc[idx_b]
    source_a = str(row_a["source_dataset"])
    source_b = str(row_b["source_dataset"])
    subtype_a = str(row_a["negative_subtype"])
    subtype_b = str(row_b["negative_subtype"])
    source_scope = "within_source" if source_a == source_b else "cross_source"
    return {
        "pair_id": f"negative_control:{row_a['email_id']}::{row_b['email_id']}",
        "record_a_id": row_a["email_id"],
        "record_b_id": row_b["email_id"],
        "source_a": source_a,
        "source_b": source_b,
        "subtype_a": subtype_a,
        "subtype_b": subtype_b,
        "subtype_pair": subtype_pair_label(subtype_a, subtype_b),
        "source_scope": source_scope,
        "source_pair": source_pair_label(source_a, source_b),
        "similarity": round(float(sim), 6),
        "similarity_band": similarity_band(float(sim)),
        "sampling_stratum": stratum,
        "review_label": "",
        "review_basis": "",
    }


def build_negative_control_sample(project_root: Path) -> pd.DataFrame:
    verify_inputs(project_root)
    manifest = pd.read_csv(
        project_root / "datasets/processed/emails/email_record_manifest_v1_working.csv",
        low_memory=False,
    )
    negatives = select_provisional_negative_population(manifest)
    candidates, _ = generate_negative_candidate_pairs(negatives)
    excluded = load_excluded_pair_keys(project_root)

    shingle_map, _ = build_near_dup_shingle_map(negatives)
    idx_list = negatives.index.tolist()
    id_to_idx = {negatives.loc[i, "email_id"]: i for i in idx_list}
    rng = np.random.default_rng(NEGATIVE_CONTROL_SEED)

    selected_rows: list[dict[str, Any]] = []
    used_keys: set[tuple[str, str]] = set(excluded)

    def try_add(row: dict[str, Any]) -> bool:
        key = canonical_pair_key(row["record_a_id"], row["record_b_id"])
        if key in used_keys:
            return False
        used_keys.add(key)
        selected_rows.append(row)
        return True

    def stratum_count(name: str) -> int:
        return sum(1 for r in selected_rows if r["sampling_stratum"] == name)

    candidate_df = candidates.copy()
    candidate_df["pair_key"] = candidate_df.apply(
        lambda r: canonical_pair_key(str(r["email_id_a"]), str(r["email_id_b"])), axis=1
    )

    lower_pool = candidate_df[
        (candidate_df["jaccard_similarity"].astype(float) >= 0.20)
        & (candidate_df["jaccard_similarity"].astype(float) <= 0.40)
    ]
    lower_pool = lower_pool[~lower_pool["pair_key"].isin(used_keys)]
    if len(lower_pool):
        priority = lower_pool[
            (lower_pool["jaccard_similarity"].astype(float) >= 0.25)
            & (lower_pool["jaccard_similarity"].astype(float) <= 0.35)
        ]
        remainder = lower_pool[~lower_pool.index.isin(priority.index)]
        ordered = pd.concat([priority, remainder], ignore_index=True)
        for _, row in ordered.drop_duplicates(subset=["pair_key"]).iterrows():
            if stratum_count("lower_boundary_probe") >= PER_STRATUM_TARGET["lower_boundary_probe"]:
                break
            idx_a = id_to_idx[row["email_id_a"]]
            idx_b = id_to_idx[row["email_id_b"]]
            if not _subjects_differ(negatives, idx_a, idx_b):
                continue
            text_a = safe_text(negatives.loc[idx_a, "subject_original"]) + "\n" + safe_text(
                negatives.loc[idx_a, "body_original"]
            )
            text_b = safe_text(negatives.loc[idx_b, "subject_original"]) + "\n" + safe_text(
                negatives.loc[idx_b, "body_original"]
            )
            if _has_template_identity(text_a, text_b):
                continue
            try_add(
                _pair_row(
                    negatives,
                    idx_a,
                    idx_b,
                    float(row["jaccard_similarity"]),
                    "lower_boundary_probe",
                )
            )

    same_source_pairs: list[tuple[int, int, float]] = []
    for _ in range(25000):
        a, b = rng.choice(idx_list, size=2, replace=False)
        if negatives.loc[a, "source_dataset"] != negatives.loc[b, "source_dataset"]:
            continue
        if not _is_hard_negative_candidate(negatives, a, b):
            continue
        sim = jaccard(shingle_map[a], shingle_map[b])
        if 0.12 <= sim <= 0.50:
            same_source_pairs.append((a, b, sim))
    rng.shuffle(same_source_pairs)
    for a, b, sim in same_source_pairs:
        if stratum_count("same_source_hard_negative") >= PER_STRATUM_TARGET["same_source_hard_negative"]:
            break
        try_add(_pair_row(negatives, a, b, sim, "same_source_hard_negative"))

    enron_idxs = [
        i
        for i in idx_list
        if negatives.loc[i, "source_dataset"] == "enron_csv"
        and negatives.loc[i, "negative_subtype"] == "HAM"
    ]
    enron_pairs: list[tuple[int, int, float]] = []
    for _ in range(15000):
        if len(enron_idxs) < 2:
            break
        a, b = rng.choice(enron_idxs, size=2, replace=False)
        if not _is_hard_negative_candidate(negatives, a, b):
            continue
        sim = jaccard(shingle_map[a], shingle_map[b])
        if 0.10 <= sim <= 0.48:
            enron_pairs.append((a, b, sim))
    rng.shuffle(enron_pairs)
    for a, b, sim in enron_pairs:
        if stratum_count("enron_ham_workplace_probe") >= PER_STRATUM_TARGET["enron_ham_workplace_probe"]:
            break
        try_add(_pair_row(negatives, a, b, sim, "enron_ham_workplace_probe"))

    for subtype, stratum in (("HAM", "same_subtype_ham_ham"), ("SPAM", "same_subtype_spam_spam")):
        subtype_idxs = [
            i for i in idx_list if negatives.loc[i, "negative_subtype"] == subtype
        ]
        pairs: list[tuple[int, int, float]] = []
        for _ in range(20000):
            if len(subtype_idxs) < 2:
                break
            a, b = rng.choice(subtype_idxs, size=2, replace=False)
            if not _is_hard_negative_candidate(negatives, a, b):
                continue
            sim = jaccard(shingle_map[a], shingle_map[b])
            if 0.10 <= sim <= 0.52:
                pairs.append((a, b, sim))
        rng.shuffle(pairs)
        for a, b, sim in pairs:
            if stratum_count(stratum) >= PER_STRATUM_TARGET[stratum]:
                break
            try_add(_pair_row(negatives, a, b, sim, stratum))

    boilerplate_pairs: list[tuple[int, int, float]] = []
    for _ in range(20000):
        a, b = rng.choice(idx_list, size=2, replace=False)
        if not _is_hard_negative_candidate(negatives, a, b):
            continue
        text_a = safe_text(negatives.loc[a, "subject_original"]) + "\n" + safe_text(
            negatives.loc[a, "body_original"]
        )
        text_b = safe_text(negatives.loc[b, "subject_original"]) + "\n" + safe_text(
            negatives.loc[b, "body_original"]
        )
        if _generic_fragment_overlap(text_a, text_b) < 2:
            continue
        sim = jaccard(shingle_map[a], shingle_map[b])
        if 0.08 <= sim <= 0.42:
            boilerplate_pairs.append((a, b, sim))
    rng.shuffle(boilerplate_pairs)
    for a, b, sim in boilerplate_pairs:
        if stratum_count("boilerplate_probe") >= PER_STRATUM_TARGET["boilerplate_probe"]:
            break
        try_add(_pair_row(negatives, a, b, sim, "boilerplate_probe"))

    theme_pairs: list[tuple[int, int, float, str]] = []
    for _ in range(20000):
        a, b = rng.choice(idx_list, size=2, replace=False)
        if not _subjects_differ(negatives, a, b):
            continue
        text_a = safe_text(negatives.loc[a, "subject_original"]) + "\n" + safe_text(
            negatives.loc[a, "body_original"]
        )
        text_b = safe_text(negatives.loc[b, "subject_original"]) + "\n" + safe_text(
            negatives.loc[b, "body_original"]
        )
        if _has_template_identity(text_a, text_b):
            continue
        themes = _theme_overlap(text_a, text_b)
        if not themes:
            continue
        sim = jaccard(shingle_map[a], shingle_map[b])
        if 0.08 <= sim <= 0.58:
            theme_pairs.append((a, b, sim, next(iter(themes))))
    rng.shuffle(theme_pairs)
    for a, b, sim, _theme in theme_pairs:
        if stratum_count("same_theme_different_template") >= PER_STRATUM_TARGET["same_theme_different_template"]:
            break
        try_add(_pair_row(negatives, a, b, sim, "same_theme_different_template"))

    cross_pool = candidate_df[candidate_df["source_scope"] == "cross_source"].copy()
    cross_pool = cross_pool[~cross_pool["pair_key"].isin(used_keys)]
    cross_pool = cross_pool.sort_values("jaccard_similarity", ascending=False)
    for _, row in cross_pool.iterrows():
        if stratum_count("cross_source_probe") >= PER_STRATUM_TARGET["cross_source_probe"]:
            break
        try_add(
            _pair_row(
                negatives,
                id_to_idx[row["email_id_a"]],
                id_to_idx[row["email_id_b"]],
                float(row["jaccard_similarity"]),
                "cross_source_probe",
            )
        )

    ham_spam_pool = candidate_df[candidate_df["subtype_pair"] == "HAM_SPAM"].copy()
    ham_spam_pool = ham_spam_pool[~ham_spam_pool["pair_key"].isin(used_keys)]
    ham_spam_pool = ham_spam_pool.sort_values("jaccard_similarity", ascending=False)
    for _, row in ham_spam_pool.iterrows():
        if stratum_count("ham_spam_conflict_probe") >= PER_STRATUM_TARGET["ham_spam_conflict_probe"]:
            break
        try_add(
            _pair_row(
                negatives,
                id_to_idx[row["email_id_a"]],
                id_to_idx[row["email_id_b"]],
                float(row["jaccard_similarity"]),
                "ham_spam_conflict_probe",
            )
        )

    from email_pipeline.preprocessing import select_blocking_shingles

    df_count: Counter[str] = Counter()
    selected_sh: dict[int, list[str]] = {}
    for idx in idx_list:
        shingles = select_blocking_shingles(shingle_map[idx], max_shingles=48)
        selected_sh[idx] = shingles
        for sh in set(shingles):
            df_count[sh] += 1
    rare = {sh for sh, c in df_count.items() if 1 < c <= 16}
    posting: defaultdict[str, list[int]] = defaultdict(list)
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
                if negatives.loc[a, "source_dataset"] != negatives.loc[b, "source_dataset"]:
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
        if stratum_count("relaxed_blocking_probe") >= PER_STRATUM_TARGET["relaxed_blocking_probe"]:
            break
        try_add(_pair_row(negatives, a, b, sim, "relaxed_blocking_probe"))

    below_pairs: list[tuple[int, int, float]] = []
    for _ in range(25000):
        a, b = rng.choice(idx_list, size=2, replace=False)
        if negatives.loc[a, "source_dataset"] != negatives.loc[b, "source_dataset"]:
            continue
        if not _subjects_differ(negatives, a, b):
            continue
        text_a = safe_text(negatives.loc[a, "subject_original"]) + "\n" + safe_text(
            negatives.loc[a, "body_original"]
        )
        text_b = safe_text(negatives.loc[b, "subject_original"]) + "\n" + safe_text(
            negatives.loc[b, "body_original"]
        )
        if _has_template_identity(text_a, text_b):
            continue
        sim = jaccard(shingle_map[a], shingle_map[b])
        if 0.08 <= sim < 0.30:
            below_pairs.append((a, b, sim))
    rng.shuffle(below_pairs)
    for a, b, sim in below_pairs:
        if stratum_count("below_threshold_probe") >= PER_STRATUM_TARGET["below_threshold_probe"]:
            break
        try_add(_pair_row(negatives, a, b, sim, "below_threshold_probe"))

    if len(selected_rows) > NEGATIVE_CONTROL_TARGET + 30:
        by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in selected_rows:
            by_stratum[row["sampling_stratum"]].append(row)
        trimmed: list[dict[str, Any]] = []
        for stratum, rows in by_stratum.items():
            target = PER_STRATUM_TARGET.get(stratum, 10)
            trimmed.extend(rows[:target])
        selected_rows = trimmed

    sample = pd.DataFrame(selected_rows).drop_duplicates(
        subset=["record_a_id", "record_b_id"]
    )
    return sample.reset_index(drop=True)


def write_frozen_control_sample(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)
    path = project_root / CONTROL_SAMPLE_REL
    if path.exists():
        df = pd.read_csv(path)
        return {
            "path": CONTROL_SAMPLE_REL,
            "rows": int(len(df)),
            "sha256": sha256_file(path),
            "sampling_seed": NEGATIVE_CONTROL_SEED,
            "stratum_distribution": df["sampling_stratum"].value_counts().astype(int).to_dict(),
            "regenerated": False,
        }

    sample = build_negative_control_sample(project_root)
    sample.to_csv(path, index=False)
    excluded = load_excluded_pair_keys(project_root)
    overlap = sum(
        1
        for _, row in sample.iterrows()
        if canonical_pair_key(row["record_a_id"], row["record_b_id"]) in excluded
    )
    if overlap:
        raise ValueError(f"Control sample overlaps original review sample: {overlap} pairs")

    return {
        "path": CONTROL_SAMPLE_REL,
        "rows": int(len(sample)),
        "sha256": sha256_file(path),
        "sampling_seed": NEGATIVE_CONTROL_SEED,
        "stratum_distribution": sample["sampling_stratum"].value_counts().astype(int).to_dict(),
        "regenerated": True,
        "review_sample_sha_provenance": {
            "documented_prior_sha256": DOCUMENTED_PRIOR_REVIEW_SAMPLE_SHA256,
            "actual_on_disk_sha256_used_by_annotation_stage": ACTUAL_REVIEW_SAMPLE_SHA256,
        },
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    info = write_frozen_control_sample(root)
    print(json.dumps(info, indent=2))
