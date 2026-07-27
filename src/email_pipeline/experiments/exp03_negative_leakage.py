"""EXP_EMAIL_03 — negative-class leakage and redundancy audit."""

from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import (
    WORKING_MANIFEST_REL,
    EXPECTED_WORKING_MANIFEST_ROWS,
    EXPECTED_WORKING_MANIFEST_SHA256,
    verify_working_manifest,
)
from email_pipeline.preprocessing import (
    build_near_dup_shingle_map,
    candidate_pairs_from_index,
    conservative_normalize,
    pairs_to_dataframe,
    preview_text,
    safe_text,
    sha256_file,
)

EXPERIMENT_ID = "EXP_EMAIL_03"
EXPERIMENT_NAME = "NEGATIVE_CLASS_LEAKAGE_AND_REDUNDANCY_AUDIT"
EXPERIMENT_VERSION = "1.0.0"
REPORT_DIR_REL = "reports/email_preprocessing/experiments/exp03_negative_leakage"

NEGATIVE_SOURCES = ["spamassassin", "ceas_08", "enron_csv", "ling"]
COMBINED_RELAXED_PARAMS = {
    "min_shared_shingles": 2,
    "max_rare_df": 16,
    "max_posting_list": 24,
}
PAIR_REVIEW_SEED = 44
PAIR_REVIEW_TARGET = 150
EXPLORATORY_CUTOFFS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
POSITIVE_EXP02_THRESHOLD = 0.30

SIMILARITY_BANDS = [
    ("lt_0.20", 0.0, 0.20),
    ("0.20_0.30", 0.20, 0.30),
    ("0.30_0.40", 0.30, 0.40),
    ("0.40_0.50", 0.40, 0.50),
    ("0.50_0.60", 0.50, 0.60),
    ("0.60_0.70", 0.60, 0.70),
    ("0.70_0.80", 0.70, 0.80),
    ("0.80_0.90", 0.80, 0.90),
    ("ge_0.90", 0.90, 1.01),
]

REVIEW_LABELS = {
    "SAME_CONTENT_OR_TEMPLATE_STRONG",
    "RELATED_CONTENT_OR_TEMPLATE",
    "NOT_RELATED",
    "AMBIGUOUS",
}


def negative_subtype(semantic_class: object) -> str:
    value = safe_text(semantic_class).lower()
    if value == "legitimate":
        return "HAM"
    if value == "spam":
        return "SPAM"
    return "OTHER"


def source_pair_label(source_a: str, source_b: str) -> str:
    return "_".join(sorted((source_a, source_b)))


def subtype_pair_label(sub_a: str, sub_b: str) -> str:
    return f"{sub_a}_{sub_b}" if sub_a <= sub_b else f"{sub_b}_{sub_a}"


def similarity_band(sim: float) -> str:
    for name, low, high in SIMILARITY_BANDS:
        if low <= sim < high or (name == "ge_0.90" and sim >= low):
            return name
    return "lt_0.20"


def select_provisional_negative_population(manifest: pd.DataFrame) -> pd.DataFrame:
    negatives = manifest[
        manifest["source_dataset"].isin(NEGATIVE_SOURCES)
        & (manifest["language"] == "en")
        & (manifest["eligibility_status"] == "ELIGIBLE")
        & manifest["is_canonical"]
    ].copy()
    negatives["negative_subtype"] = negatives["semantic_class"].map(negative_subtype)
    return negatives


def verify_inputs(project_root: Path) -> dict[str, Any]:
    manifest_info = verify_working_manifest(project_root)
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    negatives = select_provisional_negative_population(manifest)

    enron_spam_eligible = int(
        (
            (manifest["source_dataset"] == "enron_csv")
            & (manifest["semantic_class"] == "spam")
            & (manifest["eligibility_status"] == "ELIGIBLE")
            & manifest["is_canonical"]
        ).sum()
    )
    enron_spam_excluded = int(
        (
            (manifest["source_dataset"] == "enron_csv")
            & (manifest["semantic_class"] == "spam")
            & (manifest["eligibility_status"] == "EXCLUDED")
        ).sum()
    )

    composition = (
        negatives.groupby(["source_dataset", "negative_subtype"])
        .size()
        .reset_index(name="count")
    )

    return {
        **manifest_info,
        "eligible_negative_total": int(len(negatives)),
        "enron_spam_eligible_count": enron_spam_eligible,
        "enron_spam_excluded_count": enron_spam_excluded,
        "enron_spam_confirmed_excluded": enron_spam_eligible == 0,
        "composition_preview": composition.to_dict(orient="records"),
        "frozen_positive_threshold_reference": POSITIVE_EXP02_THRESHOLD,
        "threshold_not_applied_to_negatives": True,
    }


def audit_existing_duplicates(
    manifest: pd.DataFrame,
    negatives: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def group_stats(group_col: str, relationship: str) -> None:
        grouped = negatives[negatives[group_col].fillna("").astype(str).str.len() > 0].copy()
        if grouped.empty:
            rows.append(
                {
                    "audit_category": relationship,
                    "group_count": 0,
                    "records_in_groups": 0,
                    "largest_group_size": 0,
                    "ham_spam_mixed_groups": 0,
                    "cross_subtype_pair_count": 0,
                }
            )
            return
        sizes = grouped.groupby(group_col).size()
        multi = sizes[sizes > 1]
        mixed_groups = 0
        cross_subtype_pairs = 0
        for gid in multi.index:
            members = grouped[grouped[group_col] == gid]
            subtypes = set(members["negative_subtype"].tolist())
            if len(subtypes) > 1:
                mixed_groups += 1
                cross_subtype_pairs += int(len(members) * (len(members) - 1) / 2)
        rows.append(
            {
                "audit_category": relationship,
                "group_count": int(len(multi)),
                "records_in_groups": int(multi.sum()) if len(multi) else 0,
                "largest_group_size": int(multi.max()) if len(multi) else 0,
                "ham_spam_mixed_groups": mixed_groups,
                "cross_subtype_pair_count": cross_subtype_pairs,
            }
        )

    group_stats("exact_within_source_group_id", "within_source_exact_normalized")
    group_stats("norm_within_source_group_id", "within_source_normalized_content")
    cross = negatives[negatives["cross_source_duplicate_group_id"].fillna("").astype(str).str.len() > 0]
    cross_sizes = cross.groupby("cross_source_duplicate_group_id").size()
    cross_multi = cross_sizes[cross_sizes > 1]
    mixed_cross = 0
    for gid in cross_multi.index:
        members = cross[cross["cross_source_duplicate_group_id"] == gid]
        if members["negative_subtype"].nunique() > 1:
            mixed_cross += 1
    rows.append(
        {
            "audit_category": "cross_source_exact_normalized",
            "group_count": int(len(cross_multi)),
            "records_in_groups": int(cross_multi.sum()) if len(cross_multi) else 0,
            "largest_group_size": int(cross_multi.max()) if len(cross_multi) else 0,
            "ham_spam_mixed_groups": mixed_cross,
            "cross_subtype_pair_count": 0,
        }
    )

    non_canonical = manifest[
        manifest["source_dataset"].isin(NEGATIVE_SOURCES)
        & (~manifest["is_canonical"])
    ].copy()
    non_canonical["negative_subtype"] = non_canonical["semantic_class"].map(negative_subtype)
    rows.append(
        {
            "audit_category": "non_canonical_records_excluded_from_negatives",
            "group_count": int(non_canonical.shape[0]),
            "records_in_groups": int(non_canonical.shape[0]),
            "largest_group_size": None,
            "ham_spam_mixed_groups": None,
            "cross_subtype_pair_count": 0,
        }
    )

    excluded_non_canonical = non_canonical[non_canonical["eligibility_status"] == "EXCLUDED"]
    rows.append(
        {
            "audit_category": "non_canonical_excluded_disposition",
            "group_count": int(excluded_non_canonical.shape[0]),
            "records_in_groups": int(excluded_non_canonical.shape[0]),
            "largest_group_size": None,
            "ham_spam_mixed_groups": None,
            "cross_subtype_pair_count": 0,
        }
    )

    return pd.DataFrame(rows)


def build_negative_source_composition(negatives: pd.DataFrame) -> pd.DataFrame:
    total = len(negatives)
    rows = []
    for (source, subtype), count in (
        negatives.groupby(["source_dataset", "negative_subtype"]).size().items()
    ):
        rows.append(
            {
                "source_dataset": source,
                "negative_subtype": subtype,
                "count": int(count),
                "percentage_of_eligible_negatives": round(int(count) / total, 6),
            }
        )
    return pd.DataFrame(rows).sort_values(["source_dataset", "negative_subtype"])


def generate_negative_candidate_pairs(negatives: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    shingle_map, source_map = build_near_dup_shingle_map(negatives)
    params = COMBINED_RELAXED_PARAMS

    within_pairs: list[tuple[int, int, float]] = []
    for _, subset in negatives.groupby("source_dataset"):
        within_pairs.extend(
            candidate_pairs_from_index(
                subset.index.tolist(),
                shingle_map,
                require_cross_source=False,
                max_pairs=500_000,
                **params,
            )
        )
    cross_pairs = candidate_pairs_from_index(
        negatives.index.tolist(),
        shingle_map,
        require_cross_source=True,
        source_map=source_map,
        max_pairs=500_000,
        **params,
    )

    within_df = pairs_to_dataframe(
        negatives,
        within_pairs,
        scope="negative_within_source",
        review_status="NEGATIVE_NEAR_DUP_CANDIDATE",
    )
    cross_df = pairs_to_dataframe(
        negatives,
        cross_pairs,
        scope="negative_cross_source",
        review_status="NEGATIVE_NEAR_DUP_CANDIDATE",
    )
    if within_df.empty:
        pairs = cross_df
    elif cross_df.empty:
        pairs = within_df
    else:
        pairs = pd.concat([within_df, cross_df], ignore_index=True)
        pairs = pairs.drop_duplicates(subset=["email_id_a", "email_id_b"], keep="first")

    pairs = pairs.reset_index(drop=True)
    lookup = negatives.set_index("email_id", drop=False)
    pairs["source_scope"] = pairs["scope"].map(
        lambda s: "within_source" if "within" in s else "cross_source"
    )
    pairs["subtype_a"] = pairs["email_id_a"].map(lambda x: lookup.loc[x, "negative_subtype"])
    pairs["subtype_b"] = pairs["email_id_b"].map(lambda x: lookup.loc[x, "negative_subtype"])
    pairs["subtype_pair"] = pairs.apply(
        lambda r: subtype_pair_label(str(r["subtype_a"]), str(r["subtype_b"])), axis=1
    )
    pairs["source_pair"] = pairs.apply(
        lambda r: source_pair_label(
            str(lookup.loc[r["email_id_a"], "source_dataset"]),
            str(lookup.loc[r["email_id_b"], "source_dataset"]),
        ),
        axis=1,
    )
    pairs["similarity_band"] = pairs["jaccard_similarity"].astype(float).map(similarity_band)
    elapsed = time.perf_counter() - start
    return pairs, elapsed


def build_similarity_distribution(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sims = candidates["jaccard_similarity"].astype(float)
    summary_rows = [
        {
            "scope": "all_candidates",
            "pair_count": int(len(candidates)),
            "min_similarity": float(sims.min()) if len(sims) else None,
            "median_similarity": float(sims.median()) if len(sims) else None,
            "max_similarity": float(sims.max()) if len(sims) else None,
        }
    ]
    for scope_col in ["source_scope", "subtype_pair"]:
        for key, subset in candidates.groupby(scope_col):
            ss = subset["jaccard_similarity"].astype(float)
            summary_rows.append(
                {
                    "scope": f"{scope_col}:{key}",
                    "pair_count": int(len(subset)),
                    "min_similarity": float(ss.min()) if len(ss) else None,
                    "median_similarity": float(ss.median()) if len(ss) else None,
                    "max_similarity": float(ss.max()) if len(ss) else None,
                }
            )
    band_rows = []
    for band_name, _, _ in SIMILARITY_BANDS:
        count_all = int((candidates["similarity_band"] == band_name).sum())
        band_rows.append({"scope": "all", "similarity_band": band_name, "pair_count": count_all})
        for scope_col in ["source_scope", "subtype_pair"]:
            for key, subset in candidates.groupby(scope_col):
                count = int((subset["similarity_band"] == band_name).sum())
                band_rows.append(
                    {"scope": f"{scope_col}:{key}", "similarity_band": band_name, "pair_count": count}
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(band_rows)


def _connected_component_stats(edges: list[tuple[str, str]]) -> dict[str, Any]:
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
            "nodes_participating": 0,
            "connected_component_count": 0,
            "largest_component_size": 0,
            "components_gt_2": 0,
            "components_gt_5": 0,
            "components_gt_10": 0,
            "components_gt_50": 0,
            "components_gt_100": 0,
        }

    comp_sizes: Counter[int] = Counter()
    for node in nodes:
        comp_sizes[find(node)] += 1
    sizes = list(comp_sizes.values())
    return {
        "edge_count": len(edges),
        "nodes_participating": len(nodes),
        "connected_component_count": len(sizes),
        "largest_component_size": max(sizes),
        "components_gt_2": sum(1 for s in sizes if s > 2),
        "components_gt_5": sum(1 for s in sizes if s > 5),
        "components_gt_10": sum(1 for s in sizes if s > 10),
        "components_gt_50": sum(1 for s in sizes if s > 50),
        "components_gt_100": sum(1 for s in sizes if s > 100),
    }


def build_graph_diagnostics(candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cutoff in EXPLORATORY_CUTOFFS:
        subset = candidates[candidates["jaccard_similarity"].astype(float) >= cutoff]
        edges = [
            (str(r["email_id_a"]), str(r["email_id_b"]))
            for _, r in subset.iterrows()
        ]
        stats = _connected_component_stats(edges)
        rows.append({"exploratory_cutoff": cutoff, **stats})
    return pd.DataFrame(rows)


def _component_membership(edges: list[tuple[str, str]]) -> dict[str, list[str]]:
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

    for a, b in edges:
        union(a, b)
    comps: dict[str, list[str]] = defaultdict(list)
    for node in parent:
        comps[find(node)].append(node)
    return comps


def build_large_family_diagnostics(
    candidates: pd.DataFrame,
    negatives: pd.DataFrame,
) -> pd.DataFrame:
    lookup = negatives.set_index("email_id", drop=False)
    rows: list[dict[str, Any]] = []
    for cutoff in EXPLORATORY_CUTOFFS:
        subset = candidates[candidates["jaccard_similarity"].astype(float) >= cutoff]
        edges = [
            (str(r["email_id_a"]), str(r["email_id_b"]))
            for _, r in subset.iterrows()
        ]
        comps = _component_membership(edges)
        large = sorted(
            [members for members in comps.values() if len(members) >= 5],
            key=len,
            reverse=True,
        )[:5]
        for rank, members in enumerate(large, start=1):
            member_df = lookup.loc[members]
            source_counts = member_df["source_dataset"].value_counts().to_dict()
            subtype_counts = member_df["negative_subtype"].value_counts().to_dict()
            comp_edges = subset[
                subset["email_id_a"].isin(members) & subset["email_id_b"].isin(members)
            ]
            sims = comp_edges["jaccard_similarity"].astype(float)
            content_note = "uncertain"
            med_sim = float(sims.median()) if len(sims) else None
            if med_sim is not None and med_sim >= 0.90:
                content_note = "exact_or_near_exact_repetition"
            elif subtype_counts.get("SPAM", 0) > subtype_counts.get("HAM", 0):
                content_note = "spam_campaign_or_template"
            elif len(source_counts) == 1:
                content_note = "within_source_boilerplate_or_mailing_list"
            elif len(source_counts) > 1:
                content_note = "cross_source_shared_content"
            rows.append(
                {
                    "exploratory_cutoff": cutoff,
                    "component_rank": rank,
                    "component_size": len(members),
                    "source_composition": json.dumps(source_counts, sort_keys=True),
                    "subtype_composition": json.dumps(subtype_counts, sort_keys=True),
                    "median_internal_similarity": med_sim,
                    "min_internal_similarity": float(sims.min()) if len(sims) else None,
                    "max_internal_similarity": float(sims.max()) if len(sims) else None,
                    "representative_email_ids": "|".join(members[:8]),
                    "content_characterization": content_note,
                }
            )
    return pd.DataFrame(rows)


def build_cross_source_overlap(candidates: pd.DataFrame) -> pd.DataFrame:
    cross = candidates[candidates["source_scope"] == "cross_source"].copy()
    rows = []
    for source_pair, subset in cross.groupby("source_pair"):
        high = subset[subset["jaccard_similarity"].astype(float) >= 0.70]
        rep = subset.sort_values("jaccard_similarity", ascending=False).head(3)
        examples = []
        for _, r in rep.iterrows():
            examples.append(
                f"{r['email_id_a']}::{r['email_id_b']} sim={float(r['jaccard_similarity']):.3f} "
                f"{r['subtype_pair']}"
            )
        rows.append(
            {
                "source_pair": source_pair,
                "candidate_count": int(len(subset)),
                "high_similarity_ge_0_70_count": int(len(high)),
                "median_similarity": float(subset["jaccard_similarity"].median()),
                "representative_examples": " | ".join(examples),
                "likely_explanation": (
                    "shared_benchmark_content_or_cross_corpus_duplication"
                    if len(high)
                    else "moderate_template_overlap_or_generic_boilerplate"
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("candidate_count", ascending=False)


def build_ham_spam_conflicts(candidates: pd.DataFrame) -> pd.DataFrame:
    conflicts = candidates[
        (candidates["subtype_pair"] == "HAM_SPAM")
        & (candidates["jaccard_similarity"].astype(float) >= 0.50)
    ].copy()
    conflicts = conflicts.sort_values("jaccard_similarity", ascending=False)
    return conflicts[
        [
            "pair_id",
            "email_id_a",
            "email_id_b",
            "source_dataset_a",
            "source_dataset_b",
            "source_pair",
            "jaccard_similarity",
            "similarity_band",
            "subject_preview_a",
            "subject_preview_b",
        ]
    ]


def build_pair_review_sample(candidates: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(PAIR_REVIEW_SEED)
    pool = candidates.copy()
    pool["source_scope_stratum"] = pool["source_scope"]
    pool["subtype_pair_stratum"] = pool["subtype_pair"]
    pool["similarity_band_stratum"] = pool["similarity_band"]

    per_stratum = max(8, PAIR_REVIEW_TARGET // 12)
    selected_parts = []
    for _, group in pool.groupby(
        ["source_scope_stratum", "subtype_pair_stratum", "similarity_band_stratum"]
    ):
        n = min(len(group), per_stratum)
        if n == 0:
            continue
        selected_parts.append(group.sample(n=n, random_state=PAIR_REVIEW_SEED))
    sample = pd.concat(selected_parts, ignore_index=True).drop_duplicates(
        subset=["email_id_a", "email_id_b"]
    )
    if len(sample) > PAIR_REVIEW_TARGET + 30:
        sample = sample.sample(n=PAIR_REVIEW_TARGET, random_state=PAIR_REVIEW_SEED)
    elif len(sample) < 120 and len(pool) >= 120:
        extra = pool[~pool["pair_id"].isin(sample["pair_id"])].sample(
            n=min(PAIR_REVIEW_TARGET - len(sample), len(pool) - len(sample)),
            random_state=PAIR_REVIEW_SEED + 1,
        )
        sample = pd.concat([sample, extra], ignore_index=True).drop_duplicates(
            subset=["email_id_a", "email_id_b"]
        )

    sample = sample.copy()
    sample["review_label"] = ""
    sample["review_basis"] = ""
    sample["pair_role"] = "negative_leakage_probe"
    return sample.reset_index(drop=True)


def assess_threshold_transferability(candidates: pd.DataFrame) -> dict[str, Any]:
    sims = candidates["jaccard_similarity"].astype(float)
    ge_30 = int((sims >= 0.30).sum())
    ge_50 = int((sims >= 0.50).sum())
    return {
        "positive_exp02_threshold_reference": POSITIVE_EXP02_THRESHOLD,
        "threshold_selected_for_negatives": None,
        "candidate_pairs_ge_0_30": ge_30,
        "candidate_pairs_ge_0_50": ge_50,
        "transferability_assessment": (
            "The positive-class 0.30 threshold is retained as reference evidence only. "
            "Negative near-duplicate candidates span a broad similarity range; meaningful "
            "template families appear at multiple exploratory cutoffs. Blind transfer of "
            "0.30 is not supported without negative-specific reference review."
        ),
        "requires_negative_pair_review_before_threshold_selection": True,
    }


def decide_exp03_status(
    candidates: pd.DataFrame,
    graph_df: pd.DataFrame,
    ham_spam_conflicts: pd.DataFrame,
) -> tuple[str, str]:
    if len(candidates) == 0:
        return (
            "NEGATIVE_LEAKAGE_POLICY_REQUIRES_FURTHER_EVIDENCE",
            "No near-duplicate candidates were generated; further methodological review is required.",
        )
    largest = int(graph_df["largest_component_size"].max()) if len(graph_df) else 0
    high_sim = int((candidates["jaccard_similarity"].astype(float) >= 0.70).sum())
    if high_sim > 0 or largest >= 10 or len(ham_spam_conflicts) > 0:
        return (
            "NEGATIVE_PAIR_REVIEW_REQUIRED",
            "Near-duplicate candidate families, cross-source overlap, and/or HAM/SPAM high-similarity "
            "pairs were observed. Manual content review of the frozen pair sample is required before "
            "any negative leakage threshold is selected.",
        )
    return (
        "NEGATIVE_LEAKAGE_LOW_RISK",
        "Candidate near-duplicate structure appears limited at exploratory cutoffs; however, "
        "reference review remains advisable before corpus partitioning.",
    )


def write_methodology(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / REPORT_DIR_REL / "methodology.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    comp = summary["negative_composition"]
    path.write_text(
        f"""# EXP_EMAIL_03 — Negative-Class Leakage and Redundancy Audit

Experiment ID: `{EXPERIMENT_ID}`  
Version: `{EXPERIMENT_VERSION}`

## Research question

Do eligible negative emails contain within-source or cross-source near-duplicate or
template families large enough to create meaningful train/validation/test leakage if
records are partitioned independently?

## Population

Eligible negative audit population from Notebook 02 working manifest:

- sources: {", ".join(NEGATIVE_SOURCES)}
- English, canonical, `ELIGIBLE` only
- Enron spam excluded upstream
- total eligible negatives: **{summary['verification']['eligible_negative_total']}**

## Methods

1. Audit existing exact/normalized duplicate evidence from Notebook 02 (no re-canonicalization).
2. Describe negative source/subtype composition.
3. Generate near-duplicate candidates using exploratory `combined_relaxed` blocking
   (min_shared_shingles>=2, max_rare_df<=16, max_posting_list<=24) for candidate discovery only.
4. Compute conservative normalized word-5-gram Jaccard on candidates.
5. Construct experiment-only graph diagnostics at exploratory cutoffs.
6. Prepare stratified frozen pair-review sample (seed={PAIR_REVIEW_SEED}).

## Threshold policy

EXP02 positive relationship threshold = **0.30** (frozen).  
EXP03 does **not** adopt 0.30 for negative grouping without negative-specific reference review.

## Status

**{summary['exp03_status']}**

{summary['status_note']}

## Next gate

Complete manual content review of `negative_pair_review_sample.csv`, then evaluate whether a
negative leakage grouping threshold is supported independently of the positive-class rule.
""",
        encoding="utf-8",
    )


def run_experiment(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    verification = verify_inputs(project_root)
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    negatives = select_provisional_negative_population(manifest)

    dup_summary = audit_existing_duplicates(manifest, negatives)
    dup_summary.to_csv(report_dir / "existing_negative_duplicate_summary.csv", index=False)

    composition = build_negative_source_composition(negatives)
    composition.to_csv(report_dir / "negative_source_composition.csv", index=False)

    candidates, candidate_runtime = generate_negative_candidate_pairs(negatives)
    sim_dist, band_counts = build_similarity_distribution(candidates)
    sim_dist.to_csv(report_dir / "negative_similarity_distribution.csv", index=False)
    band_counts.to_csv(report_dir / "negative_similarity_band_counts.csv", index=False)

    graph_df = build_graph_diagnostics(candidates)
    graph_df.to_csv(report_dir / "negative_graph_diagnostics.csv", index=False)

    large_families = build_large_family_diagnostics(candidates, negatives)
    large_families.to_csv(report_dir / "large_negative_family_diagnostics.csv", index=False)

    cross_overlap = build_cross_source_overlap(candidates)
    cross_overlap.to_csv(report_dir / "negative_cross_source_overlap.csv", index=False)

    ham_spam = build_ham_spam_conflicts(candidates)
    ham_spam.to_csv(report_dir / "negative_ham_spam_conflict_candidates.csv", index=False)

    review_sample = build_pair_review_sample(candidates)
    review_path = report_dir / "negative_pair_review_sample.csv"
    review_sample.to_csv(review_path, index=False)
    review_sha = sha256_file(review_path)

    threshold_note = assess_threshold_transferability(candidates)
    exp03_status, status_note = decide_exp03_status(candidates, graph_df, ham_spam)

    candidate_counts = {
        "total_candidates": int(len(candidates)),
        "within_source": int((candidates["source_scope"] == "within_source").sum()),
        "cross_source": int((candidates["source_scope"] == "cross_source").sum()),
        "ham_ham": int((candidates["subtype_pair"] == "HAM_HAM").sum()),
        "spam_spam": int((candidates["subtype_pair"] == "SPAM_SPAM").sum()),
        "ham_spam": int((candidates["subtype_pair"] == "HAM_SPAM").sum()),
        "runtime_seconds": round(candidate_runtime, 3),
        "candidate_density_per_1000_negatives": round(len(candidates) / len(negatives) * 1000, 3),
    }

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_version": EXPERIMENT_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "verification": verification,
        "negative_composition": composition.to_dict(orient="records"),
        "existing_duplicate_audit": dup_summary.where(pd.notna(dup_summary), None).to_dict(orient="records"),
        "candidate_generation": {
            "method": "combined_relaxed_blocking_exploratory",
            "parameters": COMBINED_RELAXED_PARAMS,
            "note": "Exploratory candidate discovery only; not validated for negative grouping.",
            **candidate_counts,
        },
        "threshold_transferability": threshold_note,
        "review_sample": {
            "path": f"{REPORT_DIR_REL}/negative_pair_review_sample.csv",
            "rows": int(len(review_sample)),
            "sha256": review_sha,
            "sampling_seed": PAIR_REVIEW_SEED,
            "review_fields_populated": False,
        },
        "ham_spam_conflict_count_ge_0_50": int(len(ham_spam)),
        "cross_source_pair_count": candidate_counts["cross_source"],
        "graph_diagnostics_summary": graph_df.to_dict(orient="records"),
        "exp03_status": exp03_status,
        "status_note": status_note,
        "artifacts": {
            "existing_negative_duplicate_summary": f"{REPORT_DIR_REL}/existing_negative_duplicate_summary.csv",
            "negative_source_composition": f"{REPORT_DIR_REL}/negative_source_composition.csv",
            "negative_similarity_distribution": f"{REPORT_DIR_REL}/negative_similarity_distribution.csv",
            "negative_similarity_band_counts": f"{REPORT_DIR_REL}/negative_similarity_band_counts.csv",
            "negative_graph_diagnostics": f"{REPORT_DIR_REL}/negative_graph_diagnostics.csv",
            "large_negative_family_diagnostics": f"{REPORT_DIR_REL}/large_negative_family_diagnostics.csv",
            "negative_cross_source_overlap": f"{REPORT_DIR_REL}/negative_cross_source_overlap.csv",
            "negative_ham_spam_conflict_candidates": f"{REPORT_DIR_REL}/negative_ham_spam_conflict_candidates.csv",
            "negative_pair_review_sample": f"{REPORT_DIR_REL}/negative_pair_review_sample.csv",
        },
        "limitations": [
            "Reviewed-reference sampling for future threshold work is not yet performed.",
            "Candidate generation uses exploratory combined_relaxed blocking; not production validated for negatives.",
            "Positive 0.30 threshold must not be transferred without negative-specific review evidence.",
            "Source dominance is descriptive only; no balancing or undersampling performed.",
        ],
        "next_step": (
            "Complete manual content review of negative_pair_review_sample.csv using "
            "SAME_CONTENT_OR_TEMPLATE_STRONG / RELATED_CONTENT_OR_TEMPLATE / NOT_RELATED / AMBIGUOUS."
        ),
    }

    (report_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    write_methodology(project_root, summary)
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_experiment(root)
    print(json.dumps({"exp03_status": result["exp03_status"], "candidates": result["candidate_generation"]["total_candidates"]}, indent=2))
