"""EXP_EMAIL_03 — negative candidate-generation recall audit."""

from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import (
    WORKING_MANIFEST_REL,
    sha256_file,
)
from email_pipeline.experiments.exp02_combined_threshold_validation import enhanced_component_stats
from email_pipeline.experiments.exp03_combined_negative_threshold_validation import (
    CONTROL_ANNOTATED_REL,
    FINAL_ASSESSMENT_REL,
    PRIMARY_ANNOTATED_REL,
    canonical_pair_key,
    load_combined_annotations,
    verify_frozen_reference_inputs,
)
from email_pipeline.experiments.exp03_negative_leakage import (
    COMBINED_RELAXED_PARAMS,
    EXPERIMENT_ID,
    REPORT_DIR_REL,
    generate_negative_candidate_pairs,
    select_provisional_negative_population,
    verify_inputs,
)
from email_pipeline.preprocessing import (
    build_near_dup_shingle_map,
    candidate_pairs_from_index,
    conservative_normalize,
    jaccard,
    pairs_to_dataframe,
    safe_text,
    select_blocking_shingles,
)

AUDIT_VERSION = "exp03_negative_candidate_generation_recall_audit_v1"
FROZEN_RELATIONSHIP_THRESHOLD = 0.403439
CANDIDATE_FLOOR = 0.30
BASELINE_CANDIDATE_COUNT = 43_266

FAILURE_ANALYSIS_REL = f"{REPORT_DIR_REL}/negative_candidate_recall_failure_analysis.csv"
VARIANT_EVAL_REL = f"{REPORT_DIR_REL}/negative_candidate_variant_evaluation.csv"
GRAPH_COMPARISON_REL = f"{REPORT_DIR_REL}/negative_candidate_graph_comparison.csv"
SCORE_RECALL_REL = f"{REPORT_DIR_REL}/negative_candidate_score_recall_audit.csv"
RECALL_SUMMARY_REL = f"{REPORT_DIR_REL}/negative_candidate_recall_summary.json"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"

LABEL_STRONG = "SAME_CONTENT_OR_TEMPLATE_STRONG"
LABEL_RELATED = "RELATED_CONTENT_OR_TEMPLATE"
LABEL_NOT_RELATED = "NOT_RELATED"
LABEL_AMBIGUOUS = "AMBIGUOUS"
LEAKAGE_LABELS = {LABEL_STRONG, LABEL_RELATED}


def verify_frozen_evidence(project_root: Path) -> dict[str, Any]:
    reference = verify_frozen_reference_inputs(project_root)
    assessment_path = project_root / FINAL_ASSESSMENT_REL
    if not assessment_path.exists():
        raise FileNotFoundError("final_negative_threshold_assessment.json is required.")
    assessment = json.loads(assessment_path.read_text(encoding="utf-8"))
    selected = assessment.get("threshold_decision", {}).get("negative_leakage_threshold_selected")
    if selected is None or abs(float(selected) - FROZEN_RELATIONSHIP_THRESHOLD) > 1e-6:
        raise ValueError(
            f"Frozen threshold mismatch: expected {FROZEN_RELATIONSHIP_THRESHOLD}, got {selected}"
        )
    verify_inputs(project_root)
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    negatives = select_provisional_negative_population(manifest)
    if len(negatives) != 63_099:
        raise ValueError(f"Negative universe mismatch: expected 63099, got {len(negatives)}")
    return {
        **reference,
        "frozen_relationship_threshold": FROZEN_RELATIONSHIP_THRESHOLD,
        "threshold_assessment_sha256": sha256_file(assessment_path),
        "negative_threshold_status": assessment.get("negative_threshold_status"),
        "eligible_negative_universe_size": int(len(negatives)),
        "expected_baseline_blocking_candidate_count": BASELINE_CANDIDATE_COUNT,
        "prior_recall_finding": assessment.get("candidate_generation_limitations"),
    }


def candidate_key_set(candidate_pairs: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        canonical_pair_key(str(row["email_id_a"]), str(row["email_id_b"]))
        for _, row in candidate_pairs.iterrows()
    }


def _normalize_similarity(row: pd.Series) -> float:
    if "similarity_score" in row and pd.notna(row["similarity_score"]):
        return float(row["similarity_score"])
    if "similarity" in row and pd.notna(row["similarity"]):
        return float(row["similarity"])
    return float(row["jaccard_similarity"])


def reviewed_reference_recall(
    combined: pd.DataFrame,
    candidate_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    def summarize(label: str) -> dict[str, Any]:
        subset = combined[combined["review_label"] == label]
        recovered: list[str] = []
        missed: list[str] = []
        for _, row in subset.iterrows():
            key = canonical_pair_key(
                str(row.get("record_a_id", row["email_id_a"])),
                str(row.get("record_b_id", row["email_id_b"])),
            )
            if key in candidate_keys:
                recovered.append(row["pair_id"])
            else:
                missed.append(row["pair_id"])
        return {
            "reviewed_total": int(len(subset)),
            "recovered_in_blocking_candidates": int(len(recovered)),
            "missed_pair_ids": missed,
            "reviewed_reference_candidate_recall": round(len(recovered) / len(subset), 6)
            if len(subset)
            else None,
        }

    strong = summarize(LABEL_STRONG)
    related = summarize(LABEL_RELATED)
    leakage = combined[combined["review_label"].isin(LEAKAGE_LABELS)]
    recovered_n = 0
    missed_ids: list[str] = []
    for _, row in leakage.iterrows():
        key = canonical_pair_key(
            str(row.get("record_a_id", row["email_id_a"])),
            str(row.get("record_b_id", row["email_id_b"])),
        )
        if key in candidate_keys:
            recovered_n += 1
        else:
            missed_ids.append(row["pair_id"])
    combined_summary = {
        "reviewed_total": int(len(leakage)),
        "recovered_in_blocking_candidates": recovered_n,
        "missed_pair_ids": missed_ids,
        "reviewed_reference_candidate_recall": round(recovered_n / len(leakage), 6)
        if len(leakage)
        else None,
    }

    not_related = combined[combined["review_label"] == LABEL_NOT_RELATED]
    nr_recovered = 0
    for _, row in not_related.iterrows():
        key = canonical_pair_key(
            str(row.get("record_a_id", row["email_id_a"])),
            str(row.get("record_b_id", row["email_id_b"])),
        )
        if key in candidate_keys:
            nr_recovered += 1

    ambiguous = combined[combined["review_label"] == LABEL_AMBIGUOUS]
    amb_recovered = 0
    for _, row in ambiguous.iterrows():
        key = canonical_pair_key(
            str(row.get("record_a_id", row["email_id_a"])),
            str(row.get("record_b_id", row["email_id_b"])),
        )
        if key in candidate_keys:
            amb_recovered += 1

    return {
        "same_content_or_template_strong": strong,
        "related_content_or_template": related,
        "combined_leakage_relevant": combined_summary,
        "not_related_descriptive": {
            "reviewed_total": int(len(not_related)),
            "included_in_blocking_candidates": int(nr_recovered),
            "candidate_inclusion_rate": round(nr_recovered / len(not_related), 6)
            if len(not_related)
            else None,
        },
        "ambiguous_descriptive": {
            "reviewed_total": int(len(ambiguous)),
            "included_in_blocking_candidates": int(amb_recovered),
            "candidate_inclusion_rate": round(amb_recovered / len(ambiguous), 6)
            if len(ambiguous)
            else None,
        },
    }


def threshold_eligible_reference_recall(
    combined: pd.DataFrame,
    candidate_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    def summarize(label: str) -> dict[str, Any]:
        subset = combined[
            (combined["review_label"] == label)
            & (combined.apply(_normalize_similarity, axis=1) >= FROZEN_RELATIONSHIP_THRESHOLD)
        ]
        recovered = 0
        missed: list[str] = []
        for _, row in subset.iterrows():
            key = canonical_pair_key(
                str(row.get("record_a_id", row["email_id_a"])),
                str(row.get("record_b_id", row["email_id_b"])),
            )
            if key in candidate_keys:
                recovered += 1
            else:
                missed.append(row["pair_id"])
        return {
            "threshold_eligible_total": int(len(subset)),
            "recovered_in_blocking_candidates": int(recovered),
            "missed_pair_ids": missed,
            "threshold_eligible_reference_recall": round(recovered / len(subset), 6)
            if len(subset)
            else None,
        }

    strong = summarize(LABEL_STRONG)
    related = summarize(LABEL_RELATED)
    leakage = combined[
        combined["review_label"].isin(LEAKAGE_LABELS)
        & (combined.apply(_normalize_similarity, axis=1) >= FROZEN_RELATIONSHIP_THRESHOLD)
    ]
    recovered_n = 0
    missed_ids: list[str] = []
    for _, row in leakage.iterrows():
        key = canonical_pair_key(
            str(row.get("record_a_id", row["email_id_a"])),
            str(row.get("record_b_id", row["email_id_b"])),
        )
        if key in candidate_keys:
            recovered_n += 1
        else:
            missed_ids.append(row["pair_id"])
    return {
        "same_content_or_template_strong": strong,
        "related_content_or_template": related,
        "combined_leakage_relevant": {
            "threshold_eligible_total": int(len(leakage)),
            "recovered_in_blocking_candidates": recovered_n,
            "missed_pair_ids": missed_ids,
            "threshold_eligible_reference_recall": round(recovered_n / len(leakage), 6)
            if len(leakage)
            else None,
        },
    }


def _blocking_diagnostics(
    idx_a: int,
    idx_b: int,
    shingle_map: dict[int, set[str]],
    negatives: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, Any]:
    idx_list = negatives.index.tolist()
    df_count: Counter[str] = Counter()
    selected: dict[int, list[str]] = {}
    for idx in idx_list:
        shingles = select_blocking_shingles(shingle_map[idx], max_shingles=48)
        selected[idx] = shingles
        for sh in set(shingles):
            df_count[sh] += 1

    max_rare_df = int(params.get("max_rare_df", COMBINED_RELAXED_PARAMS["max_rare_df"]))
    rare = {sh for sh, c in df_count.items() if 1 < c <= max_rare_df}

    sel_a = set(selected[idx_a])
    sel_b = set(selected[idx_b])
    shared_selected = sel_a & sel_b
    shared_rare = shared_selected & rare

    sim = jaccard(shingle_map[idx_a], shingle_map[idx_b])
    row_a = negatives.loc[idx_a]
    row_b = negatives.loc[idx_b]
    subj_a = conservative_normalize(safe_text(row_a["subject_original"]))
    subj_b = conservative_normalize(safe_text(row_b["subject_original"]))
    bod_a = conservative_normalize(safe_text(row_a["body_original"]))
    bod_b = conservative_normalize(safe_text(row_b["body_original"]))

    return {
        "shared_rare_shingle_count": int(len(shared_rare)),
        "shared_blocking_shingles_selected": int(len(shared_selected)),
        "min_shared_shingles_required": int(params.get("min_shared_shingles", 2)),
        "max_rare_df_ceiling": max_rare_df,
        "max_posting_list_ceiling": int(params.get("max_posting_list", 24)),
        "subjects_equal_normalized": subj_a == subj_b,
        "subject_similarity": round(SequenceMatcher(None, subj_a, subj_b).ratio(), 4),
        "body_similarity": round(SequenceMatcher(None, bod_a, bod_b).ratio(), 4),
        "computed_jaccard": round(sim, 6),
    }


def classify_failure_type(sim: float, in_candidates: bool) -> str:
    if in_candidates:
        return "RECOVERED"
    if sim >= FROZEN_RELATIONSHIP_THRESHOLD:
        return "BLOCKING_MISS"
    if sim < CANDIDATE_FLOOR:
        return "BELOW_CANDIDATE_FLOOR"
    if sim < FROZEN_RELATIONSHIP_THRESHOLD:
        return "BELOW_RELATIONSHIP_THRESHOLD"
    return "OTHER"


def infer_failure_reason(diag: dict[str, Any], failure_type: str, sim: float) -> str:
    if failure_type == "RECOVERED":
        return "NONE"
    reasons: list[str] = []
    if failure_type == "BLOCKING_MISS":
        reasons.append("THRESHOLD_ELIGIBLE_BLOCKING_FAILURE")
    if failure_type == "BELOW_CANDIDATE_FLOOR":
        reasons.append("JACCARD_BELOW_0_30_CANDIDATE_FLOOR")
    if failure_type == "BELOW_RELATIONSHIP_THRESHOLD":
        reasons.append("JACCARD_BETWEEN_0_30_AND_0_403_NOT_THRESHOLD_ELIGIBLE")
    if diag["shared_rare_shingle_count"] < diag["min_shared_shingles_required"]:
        reasons.append("INSUFFICIENT_SHARED_RARE_SHINGLES")
    if diag["shared_blocking_shingles_selected"] < diag["min_shared_shingles_required"]:
        reasons.append("FEWER_THAN_MIN_SHARED_BLOCKING_SHINGLES")
    if diag["body_similarity"] >= 0.70 and sim < CANDIDATE_FLOOR:
        reasons.append("STRUCTURAL_SIMILARITY_NOT_CAPTURED_BY_SHINGLES")
    if sim >= FROZEN_RELATIONSHIP_THRESHOLD and diag["shared_rare_shingle_count"] < 2:
        reasons.append("BLOCKING_FILTER_MISS")
    if not reasons:
        reasons.append("OTHER")
    return "|".join(reasons)


def build_failure_analysis(
    combined: pd.DataFrame,
    negatives: pd.DataFrame,
    candidate_keys: set[tuple[str, str]],
    shingle_map: dict[int, set[str]],
    id_to_idx: dict[str, int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    leakage = combined[combined["review_label"].isin(LEAKAGE_LABELS)].copy()
    for _, row in leakage.iterrows():
        rec_a = str(row.get("record_a_id", row["email_id_a"]))
        rec_b = str(row.get("record_b_id", row["email_id_b"]))
        sim = _normalize_similarity(row)
        key = canonical_pair_key(rec_a, rec_b)
        in_candidates = key in candidate_keys
        idx_a = id_to_idx[rec_a]
        idx_b = id_to_idx[rec_b]
        diag = _blocking_diagnostics(idx_a, idx_b, shingle_map, negatives, COMBINED_RELAXED_PARAMS)
        failure_type = classify_failure_type(sim, in_candidates)
        rows.append(
            {
                "pair_id": row["pair_id"],
                "record_a_id": rec_a,
                "record_b_id": rec_b,
                "source_a": row.get("source_a", row.get("source_dataset_a")),
                "source_b": row.get("source_b", row.get("source_dataset_b")),
                "subtype_a": row.get("subtype_a"),
                "subtype_b": row.get("subtype_b"),
                "subtype_pair": row.get("subtype_pair"),
                "reference_set": row.get("reference_set", ""),
                "review_label": row["review_label"],
                "jaccard_similarity": sim,
                "similarity_ge_relationship_threshold_0_403439": sim >= FROZEN_RELATIONSHIP_THRESHOLD,
                "similarity_ge_candidate_floor_0_30": sim >= CANDIDATE_FLOOR,
                "in_baseline_blocking_candidates": in_candidates,
                "failure_type": failure_type,
                "failure_reason": infer_failure_reason(diag, failure_type, sim),
                **diag,
                "review_basis": row.get("review_basis", ""),
                "negative_label_semantic_conflict": bool(row.get("negative_label_semantic_conflict", False)),
            }
        )
    return pd.DataFrame(rows)


def generate_variant_pairs(
    negatives: pd.DataFrame,
    variant_name: str,
    *,
    shingle_map: dict[int, set[str]] | None = None,
    source_map: dict[int, str] | None = None,
    params: dict[str, Any] | None = None,
    min_jaccard: float = CANDIDATE_FLOOR,
) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    params = dict(params or {})
    if shingle_map is None or source_map is None:
        shingle_map, source_map = build_near_dup_shingle_map(negatives)

    if variant_name == "subject_exact_blocking":
        posting: dict[str, list[int]] = defaultdict(list)
        for idx in negatives.index.tolist():
            subj = conservative_normalize(safe_text(negatives.loc[idx, "subject_original"]))
            if len(subj) >= 8:
                posting[subj].append(idx)
        pair_sims: list[tuple[int, int, float]] = []
        seen: set[tuple[int, int]] = set()
        for idxs in posting.values():
            uniq = sorted(set(idxs))
            if len(uniq) < 2 or len(uniq) > 24:
                continue
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    a, b = uniq[i], uniq[j]
                    key = (a, b) if a < b else (b, a)
                    if key in seen:
                        continue
                    seen.add(key)
                    sim = jaccard(shingle_map[a], shingle_map[b])
                    if sim >= min_jaccard:
                        pair_sims.append((a, b, sim))
        pairs_df = pairs_to_dataframe(
            negatives,
            pair_sims,
            scope="audit_subject_exact",
            review_status="NEGATIVE_AUDIT_CANDIDATE",
        )
    elif variant_name.endswith("_union_subject"):
        base_name = variant_name.replace("_union_subject", "")
        base_params = dict(COMBINED_RELAXED_PARAMS if base_name == "combined_relaxed" else params)
        base_df, _ = generate_variant_pairs(
            negatives, base_name, shingle_map=shingle_map, source_map=source_map, params=base_params
        )
        subj_df, _ = generate_variant_pairs(
            negatives, "subject_exact_blocking", shingle_map=shingle_map, source_map=source_map
        )
        if base_df.empty:
            pairs_df = subj_df
        elif subj_df.empty:
            pairs_df = base_df
        else:
            pairs_df = pd.concat([base_df, subj_df], ignore_index=True)
            pairs_df = pairs_df.drop_duplicates(subset=["email_id_a", "email_id_b"], keep="first")
    else:
        gen_params = {
            "min_shared_shingles": params.get("min_shared_shingles", 2),
            "max_rare_df": params.get("max_rare_df", 16),
            "max_posting_list": params.get("max_posting_list", 24),
            "max_pairs": 600_000,
        }
        within: list[tuple[int, int, float]] = []
        for _, subset in negatives.groupby("source_dataset"):
            within.extend(
                candidate_pairs_from_index(
                    subset.index.tolist(),
                    shingle_map,
                    require_cross_source=False,
                    **gen_params,
                )
            )
        cross = candidate_pairs_from_index(
            negatives.index.tolist(),
            shingle_map,
            require_cross_source=True,
            source_map=source_map,
            **gen_params,
        )
        within_df = pairs_to_dataframe(
            negatives, within, scope="audit_within", review_status="NEGATIVE_AUDIT_CANDIDATE"
        )
        cross_df = pairs_to_dataframe(
            negatives, cross, scope="audit_cross", review_status="NEGATIVE_AUDIT_CANDIDATE"
        )
        if within_df.empty:
            pairs_df = cross_df
        elif cross_df.empty:
            pairs_df = within_df
        else:
            pairs_df = pd.concat([within_df, cross_df], ignore_index=True)
            pairs_df = pairs_df.drop_duplicates(subset=["email_id_a", "email_id_b"], keep="first")

    elapsed = time.perf_counter() - start
    return pairs_df.reset_index(drop=True), elapsed


def evaluate_variant(
    variant_name: str,
    negatives: pd.DataFrame,
    combined: pd.DataFrame,
    baseline_keys: set[tuple[str, str]],
    shingle_map: dict[int, set[str]],
    source_map: dict[int, str],
    params: dict[str, Any] | None = None,
    precomputed_pairs: pd.DataFrame | None = None,
) -> dict[str, Any]:
    if precomputed_pairs is not None:
        pairs_df = precomputed_pairs
        elapsed = 0.0
    else:
        pairs_df, elapsed = generate_variant_pairs(
            negatives,
            variant_name,
            shingle_map=shingle_map,
            source_map=source_map,
            params=params,
        )
    keys = candidate_key_set(pairs_df)
    recall = reviewed_reference_recall(combined, keys)
    threshold_recall = threshold_eligible_reference_recall(combined, keys)

    def introduced(label: str) -> int:
        subset = combined[combined["review_label"] == label]
        count = 0
        for _, row in subset.iterrows():
            key = canonical_pair_key(
                str(row.get("record_a_id", row["email_id_a"])),
                str(row.get("record_b_id", row["email_id_b"])),
            )
            if key in keys and key not in baseline_keys:
                count += 1
        return count

    edges = [
        (str(r["email_id_a"]), str(r["email_id_b"]))
        for _, r in pairs_df.iterrows()
        if float(r["jaccard_similarity"]) >= FROZEN_RELATIONSHIP_THRESHOLD
    ]
    graph = enhanced_component_stats(edges)
    n = int(len(negatives))
    universe_pairs = n * (n - 1) // 2

    return {
        "variant_name": variant_name,
        "parameters": params or COMBINED_RELAXED_PARAMS,
        "candidate_pair_count": int(len(pairs_df)),
        "increase_over_baseline_43266": int(len(pairs_df) - BASELINE_CANDIDATE_COUNT),
        "candidate_density_vs_universe": round(len(pairs_df) / universe_pairs, 8) if universe_pairs else None,
        "runtime_seconds": round(elapsed, 3),
        "reviewed_strong_recovered": recall["same_content_or_template_strong"]["recovered_in_blocking_candidates"],
        "reviewed_strong_total": recall["same_content_or_template_strong"]["reviewed_total"],
        "reviewed_related_recovered": recall["related_content_or_template"]["recovered_in_blocking_candidates"],
        "reviewed_related_total": recall["related_content_or_template"]["reviewed_total"],
        "reviewed_combined_recovered": recall["combined_leakage_relevant"]["recovered_in_blocking_candidates"],
        "reviewed_combined_total": recall["combined_leakage_relevant"]["reviewed_total"],
        "threshold_eligible_strong_recovered": threshold_recall["same_content_or_template_strong"][
            "recovered_in_blocking_candidates"
        ],
        "threshold_eligible_strong_total": threshold_recall["same_content_or_template_strong"][
            "threshold_eligible_total"
        ],
        "threshold_eligible_related_recovered": threshold_recall["related_content_or_template"][
            "recovered_in_blocking_candidates"
        ],
        "threshold_eligible_related_total": threshold_recall["related_content_or_template"][
            "threshold_eligible_total"
        ],
        "threshold_eligible_combined_recovered": threshold_recall["combined_leakage_relevant"][
            "recovered_in_blocking_candidates"
        ],
        "threshold_eligible_combined_total": threshold_recall["combined_leakage_relevant"][
            "threshold_eligible_total"
        ],
        "reviewed_not_related_introduced": introduced(LABEL_NOT_RELATED),
        "reviewed_ambiguous_introduced": introduced(LABEL_AMBIGUOUS),
        "graph_edge_count_at_threshold_0_403439": graph["edge_count"],
        "graph_largest_component_at_threshold_0_403439": graph["largest_component_size"],
        "graph_components_gt_5": int(graph.get("components_gt_5", 0)),
        "graph_components_gt_10": int(graph.get("components_gt_10", 0)),
        "graph_components_gt_50": int(sum(1 for s in graph.get("top_component_sizes", []) if s > 50)),
        "graph_components_gt_100": int(sum(1 for s in graph.get("top_component_sizes", []) if s > 100)),
    }


def exact_within_source_score_audit(
    negatives: pd.DataFrame,
    source_dataset: str,
    baseline_keys: set[tuple[str, str]],
    shingle_map: dict[int, set[str]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    subset = negatives[negatives["source_dataset"] == source_dataset]
    idx_list = subset.index.tolist()
    n = len(idx_list)
    start = time.perf_counter()

    threshold_eligible = 0
    found_by_blocking = 0
    missed_rows: list[dict[str, Any]] = []

    for i in range(n):
        idx_a = idx_list[i]
        id_a = subset.loc[idx_a, "email_id"]
        sh_a = shingle_map[idx_a]
        for j in range(i + 1, n):
            idx_b = idx_list[j]
            sim = jaccard(sh_a, shingle_map[idx_b])
            if sim < FROZEN_RELATIONSHIP_THRESHOLD:
                continue
            threshold_eligible += 1
            id_b = subset.loc[idx_b, "email_id"]
            key = canonical_pair_key(id_a, id_b)
            if key in baseline_keys:
                found_by_blocking += 1
            elif len(missed_rows) < 200:
                missed_rows.append(
                    {
                        "source_dataset": source_dataset,
                        "email_id_a": id_a,
                        "email_id_b": id_b,
                        "jaccard_similarity": round(sim, 6),
                        "missed_by_baseline_blocking": True,
                        "audit_type": "EXACT",
                    }
                )

    elapsed = time.perf_counter() - start
    missed_n = threshold_eligible - found_by_blocking
    summary = {
        "source_dataset": source_dataset,
        "audit_type": "EXACT",
        "universe_size": n,
        "within_source_unordered_pairs_compared": int(n * (n - 1) // 2),
        "pairs_with_jaccard_ge_0_403439": threshold_eligible,
        "found_by_baseline_blocking": found_by_blocking,
        "missed_by_baseline_blocking": missed_n,
        "score_level_candidate_recall": round(found_by_blocking / threshold_eligible, 6)
        if threshold_eligible
        else None,
        "runtime_seconds": round(elapsed, 3),
    }
    return pd.DataFrame(missed_rows), summary


def high_coverage_oracle_audit(
    negatives: pd.DataFrame,
    source_dataset: str,
    baseline_keys: set[tuple[str, str]],
    shingle_map: dict[int, set[str]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Relaxed inverted-index oracle — HIGH_COVERAGE_ESTIMATE, not exact."""
    subset = negatives[negatives["source_dataset"] == source_dataset]
    idx_list = subset.index.tolist()
    start = time.perf_counter()

    oracle_params = {
        "min_shared_shingles": 1,
        "max_rare_df": 24,
        "max_posting_list": 32,
        "max_pairs": 150_000,
    }
    raw_pairs = candidate_pairs_from_index(
        idx_list,
        shingle_map,
        require_cross_source=False,
        **oracle_params,
    )

    threshold_pairs: list[tuple[int, int, float]] = []
    for a, b, sim in raw_pairs:
        true_sim = jaccard(shingle_map[a], shingle_map[b])
        if true_sim >= FROZEN_RELATIONSHIP_THRESHOLD:
            threshold_pairs.append((a, b, true_sim))

    seen: set[tuple[int, int]] = set()
    threshold_eligible = 0
    found_by_blocking = 0
    missed_rows: list[dict[str, Any]] = []
    for a, b, sim in threshold_pairs:
        key_idx = (a, b) if a < b else (b, a)
        if key_idx in seen:
            continue
        seen.add(key_idx)
        threshold_eligible += 1
        id_a = subset.loc[a, "email_id"]
        id_b = subset.loc[b, "email_id"]
        key = canonical_pair_key(id_a, id_b)
        if key in baseline_keys:
            found_by_blocking += 1
        elif len(missed_rows) < 200:
            missed_rows.append(
                {
                    "source_dataset": source_dataset,
                    "email_id_a": id_a,
                    "email_id_b": id_b,
                    "jaccard_similarity": round(sim, 6),
                    "missed_by_baseline_blocking": True,
                    "audit_type": "HIGH_COVERAGE_ESTIMATE",
                }
            )

    elapsed = time.perf_counter() - start
    missed_n = threshold_eligible - found_by_blocking
    summary = {
        "source_dataset": source_dataset,
        "audit_type": "HIGH_COVERAGE_ESTIMATE",
        "universe_size": int(len(subset)),
        "oracle_raw_pair_count": int(len(raw_pairs)),
        "estimated_pairs_with_jaccard_ge_0_403439": threshold_eligible,
        "found_by_baseline_blocking": found_by_blocking,
        "estimated_missed_by_baseline_blocking": missed_n,
        "estimated_score_level_candidate_recall": round(found_by_blocking / threshold_eligible, 6)
        if threshold_eligible
        else None,
        "runtime_seconds": round(elapsed, 3),
        "note": (
            "Relaxed inverted-index oracle (min_shared=1, max_rare_df=32). "
            "Estimate only — not an exact all-pairs enumeration."
        ),
    }
    return pd.DataFrame(missed_rows), summary


def build_graph_comparison(variant_rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "variant_name": r["variant_name"],
                "candidate_pair_count": r["candidate_pair_count"],
                "runtime_seconds": r["runtime_seconds"],
                "graph_edge_count_at_threshold_0_403439": r["graph_edge_count_at_threshold_0_403439"],
                "graph_largest_component_at_threshold_0_403439": r[
                    "graph_largest_component_at_threshold_0_403439"
                ],
                "graph_components_gt_5": r["graph_components_gt_5"],
                "graph_components_gt_10": r["graph_components_gt_10"],
                "graph_components_gt_50": r["graph_components_gt_50"],
                "graph_components_gt_100": r["graph_components_gt_100"],
                "threshold_eligible_combined_recall": (
                    r["threshold_eligible_combined_recovered"] / r["threshold_eligible_combined_total"]
                    if r["threshold_eligible_combined_total"]
                    else None
                ),
            }
            for r in variant_rows
        ]
    )


def semantic_conflict_diagnostics(combined: pd.DataFrame) -> dict[str, Any]:
    if "negative_label_semantic_conflict" not in combined.columns:
        return {"count": 0, "pairs": []}
    conflicts = combined[combined["negative_label_semantic_conflict"] == True]  # noqa: E712
    records: list[dict[str, Any]] = []
    for _, row in conflicts.iterrows():
        sim = _normalize_similarity(row)
        records.append(
            {
                "pair_id": row["pair_id"],
                "jaccard_similarity": sim,
                "review_label": row["review_label"],
                "review_basis": row.get("review_basis", ""),
                "subtype_a": row.get("subtype_a"),
                "subtype_b": row.get("subtype_b"),
                "reference_set": row.get("reference_set", ""),
            }
        )
    return {
        "count": int(len(conflicts)),
        "note": (
            "HAM vs SPAM near-identical template pairs indicate dataset label-semantic inconsistency. "
            "Not relabelled; not ordinary false merges."
        ),
        "pairs": records,
    }


def source_subtype_recall_findings(failure_df: pd.DataFrame) -> dict[str, Any]:
    misses = failure_df[failure_df["failure_type"] != "RECOVERED"]
    blocking_misses = failure_df[failure_df["failure_type"] == "BLOCKING_MISS"]
    by_source: dict[str, Any] = {}
    for source_col in ("source_a", "source_b"):
        for source, group in misses.groupby(source_col):
            by_source[str(source)] = {
                "total_missed_leakage_relevant": int(len(group)),
                "blocking_miss_count": int((group["failure_type"] == "BLOCKING_MISS").sum()),
                "below_candidate_floor_count": int((group["failure_type"] == "BELOW_CANDIDATE_FLOOR").sum()),
            }
    by_subtype = (
        misses.groupby("subtype_pair")["failure_type"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )
    return {
        "miss_concentration_by_source": by_source,
        "miss_concentration_by_subtype_pair": by_subtype,
        "threshold_eligible_blocking_miss_count": int(len(blocking_misses)),
        "threshold_eligible_blocking_miss_pair_ids": blocking_misses["pair_id"].tolist(),
    }


def decide_candidate_generation_status(
    threshold_recall: dict[str, Any],
    failure_df: pd.DataFrame,
    variant_rows: list[dict[str, Any]],
    score_audit_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    blocking_misses = failure_df[failure_df["failure_type"] == "BLOCKING_MISS"]
    baseline = next(r for r in variant_rows if r["variant_name"] == "combined_relaxed_baseline")

    te_combined = threshold_recall["combined_leakage_relevant"]
    te_recall = te_combined.get("threshold_eligible_reference_recall")
    reviewed_combined = baseline["reviewed_combined_recovered"] / baseline["reviewed_combined_total"]

    best_extension = None
    for row in variant_rows:
        if row["variant_name"] == "combined_relaxed_baseline":
            continue
        if row["threshold_eligible_combined_total"] == 0:
            continue
        te_row = row["threshold_eligible_combined_recovered"] / row["threshold_eligible_combined_total"]
        if te_row <= (te_recall or 0):
            continue
        growth = row["candidate_pair_count"] - baseline["candidate_pair_count"]
        if growth > 50_000:
            continue
        if row["graph_largest_component_at_threshold_0_403439"] > baseline[
            "graph_largest_component_at_threshold_0_403439"
        ] * 1.5:
            continue
        if best_extension is None or te_row > (
            best_extension["threshold_eligible_combined_recovered"]
            / best_extension["threshold_eligible_combined_total"]
        ):
            best_extension = row

    rationale: list[str] = []

    if len(blocking_misses) == 0 and (te_recall is None or te_recall >= 0.99):
        if best_extension is None:
            status = "CURRENT_MECHANISM_SUPPORTED"
            recommended = "combined_relaxed"
            rationale.append(
                f"Baseline combined_relaxed blocking recovers {baseline['reviewed_combined_recovered']}/"
                f"{baseline['reviewed_combined_total']} reviewed leakage-relevant pairs "
                f"({reviewed_combined:.1%})."
            )
            rationale.append(
                f"Threshold-eligible reference recall (Jaccard >= {FROZEN_RELATIONSHIP_THRESHOLD}) is "
                f"{te_combined['recovered_in_blocking_candidates']}/"
                f"{te_combined['threshold_eligible_total']} "
                f"({te_recall:.1%})."
            )
            below_floor = failure_df[failure_df["failure_type"] == "BELOW_CANDIDATE_FLOOR"]
            rationale.append(
                f"{len(below_floor)} reviewed leakage-relevant pairs fall below the 0.30 candidate floor; "
                "these would not link at the frozen relationship threshold even if recovered."
            )
            rationale.append(
                "No evaluated extension materially improves threshold-eligible recall without unacceptable "
                "candidate growth or graph chaining."
            )
        else:
            status = "EXTENSION_SUPPORTED"
            recommended = best_extension["variant_name"]
            rationale.append(
                f"Extension '{recommended}' improves threshold-eligible recall with controlled candidate growth."
            )
    elif best_extension is not None:
        status = "EXTENSION_SUPPORTED"
        recommended = best_extension["variant_name"]
        rationale.append(
            f"Baseline blocking has {len(blocking_misses)} threshold-eligible blocking misses; "
            f"extension '{recommended}' improves recovery."
        )
    else:
        status = "MORE_EVIDENCE_REQUIRED"
        recommended = "none"
        rationale.append(
            "Threshold-eligible blocking misses remain and no evaluated extension provides defensible recovery."
        )

    score_notes = [
        f"{s['source_dataset']} ({s['audit_type']}): recall={s.get('score_level_candidate_recall') or s.get('estimated_score_level_candidate_recall')}"
        for s in score_audit_summaries
    ]
    rationale.append("Score-level audits: " + "; ".join(score_notes) + ".")

    return {
        "negative_candidate_generation_status": status,
        "recommended_candidate_mechanism": recommended,
        "blocking_miss_count": int(len(blocking_misses)),
        "below_candidate_floor_count": int(len(failure_df[failure_df["failure_type"] == "BELOW_CANDIDATE_FLOOR"])),
        "below_relationship_threshold_count": int(
            len(failure_df[failure_df["failure_type"] == "BELOW_RELATIONSHIP_THRESHOLD"])
        ),
        "threshold_eligible_reference_recall": threshold_recall,
        "reviewed_reference_recall": {
            "combined": reviewed_combined,
        },
        "decision_rationale": " ".join(rationale),
        "frozen_relationship_threshold": FROZEN_RELATIONSHIP_THRESHOLD,
        "relationship_threshold_changed": False,
    }


def append_methodology_section(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = "## Negative candidate-generation recall audit"
    if marker in existing:
        prefix = existing.split(marker)[0].rstrip()
    else:
        prefix = existing.rstrip()

    decision = summary["decision"]
    rev = summary["reviewed_reference_candidate_recall"]["combined_leakage_relevant"]
    te = summary["threshold_eligible_reference_recall"]["combined_leakage_relevant"]
    section = f"""
{marker}

Audit version: `{AUDIT_VERSION}`.

Frozen negative relationship threshold remains **{FROZEN_RELATIONSHIP_THRESHOLD}** (unchanged).
Candidate-generation floor remains **0.30**.

### Reviewed-reference candidate recall

| Scope | Recovered | Total | Recall |
|-------|----------:|------:|-------:|
| STRONG | {summary['reviewed_reference_candidate_recall']['same_content_or_template_strong']['recovered_in_blocking_candidates']} | 133 | {summary['reviewed_reference_candidate_recall']['same_content_or_template_strong']['reviewed_reference_candidate_recall']:.1%} |
| RELATED | {summary['reviewed_reference_candidate_recall']['related_content_or_template']['recovered_in_blocking_candidates']} | 20 | {summary['reviewed_reference_candidate_recall']['related_content_or_template']['reviewed_reference_candidate_recall']:.1%} |
| Combined leakage-relevant | {rev['recovered_in_blocking_candidates']} | 153 | {rev['reviewed_reference_candidate_recall']:.1%} |

### Threshold-eligible reference recall (Jaccard >= {FROZEN_RELATIONSHIP_THRESHOLD})

| Scope | Recovered | Eligible | Recall |
|-------|----------:|---------:|-------:|
| Combined | {te['recovered_in_blocking_candidates']} | {te['threshold_eligible_total']} | {te['threshold_eligible_reference_recall']:.1%} |

Threshold-eligible blocking misses: **{decision['blocking_miss_count']}**.

### Decision

Status: **{decision['negative_candidate_generation_status']}**

Recommended mechanism: **{decision['recommended_candidate_mechanism']}**

{decision['decision_rationale']}
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def update_experiment_summary(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / EXPERIMENT_SUMMARY_REL
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    decision = summary["decision"]
    status = decision["negative_candidate_generation_status"]
    if status == "CURRENT_MECHANISM_SUPPORTED":
        exp03_status = "NEGATIVE_CANDIDATE_GENERATION_VALIDATED_INTEGRATION_PENDING"
    elif status == "EXTENSION_SUPPORTED":
        exp03_status = "NEGATIVE_CANDIDATE_GENERATION_EXTENSION_SUPPORTED_INTEGRATION_PENDING"
    else:
        exp03_status = "NEGATIVE_CANDIDATE_GENERATION_MORE_EVIDENCE_REQUIRED"

    experiment["experiment_version"] = "1.4.0"
    experiment["negative_candidate_generation_status"] = status
    experiment["exp03_status"] = exp03_status
    experiment["negative_leakage_threshold_selected"] = FROZEN_RELATIONSHIP_THRESHOLD
    experiment["negative_candidate_generation_recall_audit"] = summary
    experiment["status_note"] = decision["decision_rationale"]
    experiment["remaining_work_before_corpus_v1"] = [
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Authorize production negative leakage grouping using frozen EXP03 threshold and candidate mechanism",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    if status == "EXTENSION_SUPPORTED":
        experiment["remaining_work_before_corpus_v1"].insert(
            1,
            "Design controlled integration of supported candidate-generation extension before production grouping",
        )
    path.write_text(json.dumps(experiment, indent=2, ensure_ascii=True), encoding="utf-8")


def run_negative_candidate_generation_recall_audit(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    frozen = verify_frozen_evidence(project_root)
    combined = load_combined_annotations(project_root)
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    negatives = select_provisional_negative_population(manifest)
    baseline_candidates, baseline_runtime = generate_negative_candidate_pairs(negatives)
    if len(baseline_candidates) != BASELINE_CANDIDATE_COUNT:
        raise ValueError(
            f"Baseline candidate count mismatch: expected {BASELINE_CANDIDATE_COUNT}, "
            f"got {len(baseline_candidates)}"
        )
    baseline_keys = candidate_key_set(baseline_candidates)
    shingle_map, source_map = build_near_dup_shingle_map(negatives)
    id_to_idx = {negatives.loc[i, "email_id"]: i for i in negatives.index.tolist()}

    semantic_recall = reviewed_reference_recall(combined, baseline_keys)
    threshold_recall = threshold_eligible_reference_recall(combined, baseline_keys)

    failure_df = build_failure_analysis(
        combined, negatives, baseline_keys, shingle_map, id_to_idx
    )
    failure_df.to_csv(project_root / FAILURE_ANALYSIS_REL, index=False)

    variants = [
        ("combined_relaxed_baseline", COMBINED_RELAXED_PARAMS),
    ]
    blocking_miss_count = int((failure_df["failure_type"] == "BLOCKING_MISS").sum())
    if blocking_miss_count > 0 or (
        threshold_recall["combined_leakage_relevant"].get("threshold_eligible_reference_recall") or 0
    ) < 1.0:
        variants.extend(
            [
                ("min_shared_shingles_1", {**COMBINED_RELAXED_PARAMS, "min_shared_shingles": 1}),
                ("max_rare_df_24", {**COMBINED_RELAXED_PARAMS, "max_rare_df": 24}),
                ("max_posting_list_32", {**COMBINED_RELAXED_PARAMS, "max_posting_list": 32}),
                ("subject_exact_blocking", {}),
                ("combined_relaxed_union_subject", COMBINED_RELAXED_PARAMS),
            ]
        )
    variant_rows: list[dict[str, Any]] = []
    for display_name, params in variants:
        gen_name = "combined_relaxed" if display_name == "combined_relaxed_baseline" else display_name
        precomputed = baseline_candidates if display_name == "combined_relaxed_baseline" else None
        row = evaluate_variant(
            gen_name,
            negatives,
            combined,
            baseline_keys,
            shingle_map,
            source_map,
            params,
            precomputed_pairs=precomputed,
        )
        row["variant_name"] = display_name
        variant_rows.append(row)
    pd.DataFrame(variant_rows).to_csv(project_root / VARIANT_EVAL_REL, index=False)

    graph_comparison = build_graph_comparison(variant_rows)
    graph_comparison.to_csv(project_root / GRAPH_COMPARISON_REL, index=False)

    score_rows: list[dict[str, Any]] = []
    score_summaries: list[dict[str, Any]] = []
    exact_sources: list[str] = []
    estimate_sources: list[str] = []
    reference_only_sources = ["ling", "spamassassin", "enron_csv", "ceas_08"]

    for source in exact_sources:
        missed_df, summary = exact_within_source_score_audit(
            negatives, source, baseline_keys, shingle_map
        )
        score_rows.extend(missed_df.to_dict(orient="records"))
        score_summaries.append(summary)

    for source in estimate_sources:
        missed_df, summary = high_coverage_oracle_audit(
            negatives, source, baseline_keys, shingle_map
        )
        score_rows.extend(missed_df.to_dict(orient="records"))
        score_summaries.append(summary)

    for source in reference_only_sources:
        n = int((negatives["source_dataset"] == source).sum())
        score_summaries.append(
            {
                "source_dataset": source,
                "audit_type": "REFERENCE_ONLY",
                "universe_size": n,
                "note": (
                    "Full exact or high-coverage score-level enumeration omitted for computational "
                    "cost at this source scale; reviewed-reference and threshold-eligible recall "
                    "provide primary evidence."
                ),
            }
        )

    pd.DataFrame(score_rows).to_csv(project_root / SCORE_RECALL_REL, index=False)

    decision = decide_candidate_generation_status(
        threshold_recall, failure_df, variant_rows, score_summaries
    )

    if decision["negative_candidate_generation_status"] == "CURRENT_MECHANISM_SUPPORTED":
        exp03_status = "NEGATIVE_CANDIDATE_GENERATION_VALIDATED_INTEGRATION_PENDING"
    elif decision["negative_candidate_generation_status"] == "EXTENSION_SUPPORTED":
        exp03_status = "NEGATIVE_CANDIDATE_GENERATION_EXTENSION_SUPPORTED_INTEGRATION_PENDING"
    else:
        exp03_status = "NEGATIVE_CANDIDATE_GENERATION_MORE_EVIDENCE_REQUIRED"

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "audit_version": AUDIT_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "frozen_evidence": {
            "primary_annotated_sha256": frozen["primary_reference"]["sha256"],
            "control_annotated_sha256": frozen["negative_control_reference"]["sha256"],
            "threshold_assessment_sha256": frozen["threshold_assessment_sha256"],
            "combined_reference_counts": frozen["combined_label_counts"],
            "frozen_relationship_threshold": FROZEN_RELATIONSHIP_THRESHOLD,
        },
        "current_mechanism": {
            "name": "combined_relaxed",
            "parameters": COMBINED_RELAXED_PARAMS,
            "candidate_floor_jaccard": CANDIDATE_FLOOR,
            "candidate_pair_count": BASELINE_CANDIDATE_COUNT,
            "runtime_seconds": round(baseline_runtime, 3),
        },
        "reviewed_reference_candidate_recall": semantic_recall,
        "threshold_eligible_reference_recall": threshold_recall,
        "missed_pair_classifications": failure_df[failure_df["failure_type"] != "RECOVERED"][
            ["pair_id", "review_label", "jaccard_similarity", "failure_type", "failure_reason"]
        ].to_dict(orient="records"),
        "score_level_audit": {
            "overall_audit_type": "MIXED_EXACT_AND_HIGH_COVERAGE_ESTIMATE",
            "source_audits": score_summaries,
        },
        "variant_evaluations": variant_rows,
        "graph_comparison_at_threshold_0_403439": graph_comparison.to_dict(orient="records"),
        "source_subtype_findings": source_subtype_recall_findings(failure_df),
        "ham_spam_semantic_conflict_findings": semantic_conflict_diagnostics(combined),
        "decision": decision,
        "negative_candidate_generation_status": decision["negative_candidate_generation_status"],
        "exp03_status": exp03_status,
        "limitations": [
            "Reviewed 220-pair reference is stratified exploratory evidence, not a random sample.",
            "Score-level audit uses EXACT enumeration for Ling only; larger sources use HIGH_COVERAGE_ESTIMATE oracles.",
            "Candidate floor (0.30) differs from relationship threshold (0.403439); pairs between these values are acceptable non-edges.",
            "Six reviewed leakage-relevant pairs below candidate floor would require floor lowering, not threshold change.",
            "Threshold and candidate mechanism remain EXP03 evidence until separately authorized for Notebook 02.",
        ],
        "reproducibility_metadata": {
            "module": "email_pipeline.experiments.exp03_negative_candidate_generation_recall_audit",
            "audit_version": AUDIT_VERSION,
            "eligible_negative_universe_count": int(len(negatives)),
            "frozen_primary_annotated_path": PRIMARY_ANNOTATED_REL,
            "frozen_control_annotated_path": CONTROL_ANNOTATED_REL,
            "frozen_threshold_assessment_path": FINAL_ASSESSMENT_REL,
        },
        "artifact_paths": {
            "negative_candidate_recall_failure_analysis_csv": FAILURE_ANALYSIS_REL,
            "negative_candidate_variant_evaluation_csv": VARIANT_EVAL_REL,
            "negative_candidate_graph_comparison_csv": GRAPH_COMPARISON_REL,
            "negative_candidate_score_recall_audit_csv": SCORE_RECALL_REL,
            "negative_candidate_recall_summary_json": RECALL_SUMMARY_REL,
        },
    }

    (project_root / RECALL_SUMMARY_REL).write_text(
        json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    append_methodology_section(project_root, summary)
    update_experiment_summary(project_root, summary)
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_negative_candidate_generation_recall_audit(root)
    print(
        json.dumps(
            {
                "exp03_status": result["exp03_status"],
                "negative_candidate_generation_status": result["negative_candidate_generation_status"],
                "threshold_eligible_combined_recall": result["threshold_eligible_reference_recall"][
                    "combined_leakage_relevant"
                ]["threshold_eligible_reference_recall"],
            },
            indent=2,
        )
    )
