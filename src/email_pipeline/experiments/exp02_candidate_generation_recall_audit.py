"""EXP_EMAIL_02 — candidate-generation recall audit."""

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
    EXPERIMENT_ID,
    NEAR_DUP_CANDIDATE_MIN_JACCARD,
    REPORT_DIR_REL,
    WORKING_MANIFEST_REL,
    generate_positive_candidate_pairs,
    select_provisional_positive_population,
    sha256_file,
    verify_working_manifest,
)
from email_pipeline.experiments.exp02_combined_threshold_validation import (
    DOCUMENTED_PRIOR_NEGATIVE_SAMPLE_SHA256,
    EXPECTED_COMBINED_COUNTS,
    EXPECTED_NEGATIVE_ANNOTATED_SHA256,
    EXPECTED_NEGATIVE_SAMPLE_SHA256,
    EXPECTED_PRIMARY_SHA256,
    FINAL_ASSESSMENT_REL,
    NEGATIVE_ANNOTATED_REL,
    PRIMARY_ANNOTATED_REL,
    canonical_pair_key,
    load_combined_annotations,
    verify_frozen_reference_inputs,
)
from email_pipeline.experiments.exp02_combined_threshold_validation import enhanced_component_stats
from email_pipeline.preprocessing import (
    build_near_dup_shingle_map,
    candidate_pairs_from_index,
    conservative_normalize,
    jaccard,
    safe_text,
    select_blocking_shingles,
    word_shingles,
)

AUDIT_VERSION = "exp02_candidate_generation_recall_audit_v1"
FROZEN_THRESHOLD = 0.30

FAILURE_ANALYSIS_REL = f"{REPORT_DIR_REL}/candidate_generation_failure_analysis.csv"
VARIANT_EVAL_REL = f"{REPORT_DIR_REL}/candidate_generation_variant_evaluation.csv"
RECALL_SUMMARY_REL = f"{REPORT_DIR_REL}/candidate_generation_recall_summary.json"
EXACT_RECALL_REL = f"{REPORT_DIR_REL}/candidate_generation_exact_recall_audit.csv"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"

LEAKAGE_LABELS = {"SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE"}


def verify_frozen_evidence(project_root: Path) -> dict[str, Any]:
    reference = verify_frozen_reference_inputs(project_root)
    assessment_path = project_root / FINAL_ASSESSMENT_REL
    if not assessment_path.exists():
        raise FileNotFoundError("final_threshold_assessment.json is required for recall audit.")
    assessment = json.loads(assessment_path.read_text(encoding="utf-8"))
    threshold = assessment.get("threshold_decision", {}).get("final_threshold")
    if threshold is None or abs(float(threshold) - FROZEN_THRESHOLD) > 1e-9:
        raise ValueError(
            f"Frozen threshold mismatch: expected {FROZEN_THRESHOLD}, got {threshold}"
        )

    verify_working_manifest(project_root)
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    positives = select_provisional_positive_population(manifest)
    baseline_candidates = generate_positive_candidate_pairs(positives)

    if len(positives) != 1493:
        raise ValueError(f"Positive universe mismatch: expected 1493, got {len(positives)}")
    if len(baseline_candidates) != 600:
        raise ValueError(
            f"Baseline candidate count mismatch: expected 600, got {len(baseline_candidates)}"
        )

    return {
        **reference,
        "frozen_threshold": FROZEN_THRESHOLD,
        "threshold_assessment_sha256": sha256_file(assessment_path),
        "threshold_decision_status": assessment["threshold_decision"]["decision_status"],
        "positive_universe_size": int(len(positives)),
        "baseline_blocking_candidate_count": int(len(baseline_candidates)),
        "prior_recall_finding": assessment["candidate_generation_recall"],
    }


def candidate_key_set(candidate_pairs: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        canonical_pair_key(str(row["email_id_a"]), str(row["email_id_b"]))
        for _, row in candidate_pairs.iterrows()
    }


def reviewed_reference_recall(
    combined: pd.DataFrame,
    candidate_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    def summarize(label: str) -> dict[str, Any]:
        subset = combined[combined["review_label"] == label]
        recovered: list[str] = []
        missed: list[str] = []
        for _, row in subset.iterrows():
            key = canonical_pair_key(row["record_a_id"], row["record_b_id"])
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

    strong = summarize("SAME_TEMPLATE_STRONG")
    related = summarize("RELATED_TEMPLATE")
    leakage = combined[combined["review_label"].isin(LEAKAGE_LABELS)]
    recovered_n = 0
    missed_ids: list[str] = []
    for _, row in leakage.iterrows():
        key = canonical_pair_key(row["record_a_id"], row["record_b_id"])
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
    return {
        "same_template_strong": strong,
        "related_template": related,
        "combined_leakage_relevant": combined_summary,
    }


def _blocking_diagnostics(
    idx_a: int,
    idx_b: int,
    shingle_map: dict[int, set[str]],
    positives: pd.DataFrame,
) -> dict[str, Any]:
    idx_list = positives.index.tolist()
    df_count: Counter[str] = Counter()
    selected: dict[int, list[str]] = {}
    for idx in idx_list:
        shingles = select_blocking_shingles(shingle_map[idx], max_shingles=48)
        selected[idx] = shingles
        for sh in set(shingles):
            df_count[sh] += 1

    rare_8 = {sh for sh, c in df_count.items() if 1 < c <= 8}
    rare_16 = {sh for sh, c in df_count.items() if 1 < c <= 16}

    sel_a = set(selected[idx_a])
    sel_b = set(selected[idx_b])
    shared_selected = sel_a & sel_b
    shared_rare_8 = shared_selected & rare_8
    shared_rare_16 = shared_selected & rare_16

    sim = jaccard(shingle_map[idx_a], shingle_map[idx_b])
    row_a = positives.loc[idx_a]
    row_b = positives.loc[idx_b]
    subj_a = conservative_normalize(safe_text(row_a["subject_original"]))
    subj_b = conservative_normalize(safe_text(row_b["subject_original"]))
    bod_a = conservative_normalize(safe_text(row_a["body_original"]))
    bod_b = conservative_normalize(safe_text(row_b["body_original"]))

    return {
        "jaccard_similarity": round(sim, 6),
        "shared_blocking_shingles_selected": int(len(shared_selected)),
        "shared_rare_shingles_df_le_8": int(len(shared_rare_8)),
        "shared_rare_shingles_df_le_16": int(len(shared_rare_16)),
        "subjects_equal_normalized": subj_a == subj_b,
        "subject_similarity": round(SequenceMatcher(None, subj_a, subj_b).ratio(), 4),
        "body_similarity": round(SequenceMatcher(None, bod_a, bod_b).ratio(), 4),
        "body_length_a": len(bod_a),
        "body_length_b": len(bod_b),
    }


def classify_failure_type(sim: float, in_candidates: bool) -> str:
    if in_candidates:
        return "RECOVERED"
    if sim < FROZEN_THRESHOLD:
        return "BELOW_THRESHOLD_RELATED_OR_STRONG"
    return "BLOCKING_MISS"


def infer_failure_causes(diag: dict[str, Any], failure_type: str) -> str:
    causes: list[str] = []
    if failure_type == "RECOVERED":
        return "NONE"
    if failure_type == "BELOW_THRESHOLD_RELATED_OR_STRONG":
        causes.append("JACCARD_BELOW_0_30")
    if diag["shared_rare_shingles_df_le_8"] < 3:
        causes.append("INSUFFICIENT_SHARED_RARE_SHINGLES")
    if diag["shared_blocking_shingles_selected"] < 3:
        causes.append("FEWER_THAN_MIN_SHARED_BLOCKING_SHINGLES")
    if diag["body_length_a"] < 120 or diag["body_length_b"] < 120:
        causes.append("SHORT_TEXT")
    if not diag["subjects_equal_normalized"] and diag["subject_similarity"] < 0.75:
        causes.append("SUBJECT_REWRITE")
    if diag["body_similarity"] >= 0.70 and diag["jaccard_similarity"] < FROZEN_THRESHOLD:
        causes.append("STRUCTURAL_SIMILARITY_NOT_CAPTURED_BY_SHINGLES")
    if diag["jaccard_similarity"] >= FROZEN_THRESHOLD and diag["shared_rare_shingles_df_le_8"] < 3:
        causes.append("BLOCKING_FILTER_MISS")
    if not causes:
        causes.append("OTHER")
    return "|".join(causes)


def build_failure_analysis(
    combined: pd.DataFrame,
    positives: pd.DataFrame,
    candidate_keys: set[tuple[str, str]],
    shingle_map: dict[int, set[str]],
    id_to_idx: dict[str, int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    leakage = combined[combined["review_label"].isin(LEAKAGE_LABELS)].copy()
    for _, row in leakage.iterrows():
        rec_a = str(row["record_a_id"])
        rec_b = str(row["record_b_id"])
        key = canonical_pair_key(rec_a, rec_b)
        in_candidates = key in candidate_keys
        idx_a = id_to_idx[rec_a]
        idx_b = id_to_idx[rec_b]
        diag = _blocking_diagnostics(idx_a, idx_b, shingle_map, positives)
        failure_type = classify_failure_type(float(row["similarity_score"]), in_candidates)
        rows.append(
            {
                "pair_id": row["pair_id"],
                "record_a_id": rec_a,
                "record_b_id": rec_b,
                "review_label": row["review_label"],
                "reference_set": row.get("reference_set", ""),
                "similarity_score": float(row["similarity_score"]),
                "in_baseline_blocking_candidates": in_candidates,
                "failure_type": failure_type,
                "failure_causes": infer_failure_causes(diag, failure_type),
                **diag,
                "review_basis": row.get("review_basis", ""),
            }
        )
    return pd.DataFrame(rows)


def generate_variant_pairs(
    positives: pd.DataFrame,
    variant_name: str,
    *,
    shingle_map: dict[int, set[str]] | None = None,
    source_map: dict[int, str] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    params = params or {}
    idx_list = positives.index.tolist()

    if variant_name == "subject_exact_blocking":
        posting: dict[str, list[int]] = defaultdict(list)
        for idx in idx_list:
            subj = conservative_normalize(safe_text(positives.loc[idx, "subject_original"]))
            if len(subj) >= 8:
                posting[subj].append(idx)
        pair_sims: list[tuple[int, int, float]] = []
        seen: set[tuple[int, int]] = set()
        if shingle_map is None or source_map is None:
            shingle_map, source_map = build_near_dup_shingle_map(positives)
        for idxs in posting.values():
            uniq = sorted(set(idxs))
            if len(uniq) < 2 or len(uniq) > 24:
                continue
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    a, b = uniq[i], uniq[j]
                    if source_map[a] != source_map[b]:
                        continue
                    key = (a, b) if a < b else (b, a)
                    if key in seen:
                        continue
                    seen.add(key)
                    sim = jaccard(shingle_map[a], shingle_map[b])
                    if sim >= NEAR_DUP_CANDIDATE_MIN_JACCARD:
                        pair_sims.append((a, b, sim))
        from email_pipeline.experiments.exp02_campaign_grouping import pairs_to_dataframe

        pairs_df = pairs_to_dataframe(
            positives,
            pair_sims,
            scope="audit_subject_exact",
            review_status="AUDIT_CANDIDATE",
        )
    else:
        if shingle_map is None or source_map is None:
            shingle_map, source_map = build_near_dup_shingle_map(positives)
        within: list[tuple[int, int, float]] = []
        for _, subset in positives.groupby("source_dataset"):
            within.extend(
                candidate_pairs_from_index(
                    subset.index.tolist(),
                    shingle_map,
                    require_cross_source=False,
                    **params,
                )
            )
        cross = candidate_pairs_from_index(
            positives.index.tolist(),
            shingle_map,
            require_cross_source=True,
            source_map=source_map,
            **params,
        )
        from email_pipeline.experiments.exp02_campaign_grouping import pairs_to_dataframe

        within_df = pairs_to_dataframe(
            positives, within, scope="audit_within", review_status="AUDIT_CANDIDATE"
        )
        cross_df = pairs_to_dataframe(
            positives, cross, scope="audit_cross", review_status="AUDIT_CANDIDATE"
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
    positives: pd.DataFrame,
    combined: pd.DataFrame,
    baseline_keys: set[tuple[str, str]],
    shingle_map: dict[int, set[str]],
    source_map: dict[int, str],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pairs_df, elapsed = generate_variant_pairs(
        positives,
        variant_name,
        shingle_map=shingle_map,
        source_map=source_map,
        params=params,
    )
    keys = candidate_key_set(pairs_df)
    recall = reviewed_reference_recall(combined, keys)
    overlap = len(keys & baseline_keys)
    new_keys = keys - baseline_keys

    def introduced(label: str) -> int:
        subset = combined[combined["review_label"] == label]
        count = 0
        for _, row in subset.iterrows():
            key = canonical_pair_key(row["record_a_id"], row["record_b_id"])
            if key in new_keys:
                count += 1
        return count

    edges = [
        (str(r["email_id_a"]), str(r["email_id_b"]))
        for _, r in pairs_df.iterrows()
        if float(r["jaccard_similarity"]) >= FROZEN_THRESHOLD
    ]
    graph = enhanced_component_stats(edges)

    return {
        "variant_name": variant_name,
        "parameters": params or {},
        "candidate_pair_count": int(len(pairs_df)),
        "increase_over_baseline_600": int(len(pairs_df) - 600),
        "overlap_with_baseline": overlap,
        "new_candidate_pairs": int(len(new_keys)),
        "reviewed_strong_recovered": recall["same_template_strong"]["recovered_in_blocking_candidates"],
        "reviewed_strong_total": recall["same_template_strong"]["reviewed_total"],
        "reviewed_related_recovered": recall["related_template"]["recovered_in_blocking_candidates"],
        "reviewed_related_total": recall["related_template"]["reviewed_total"],
        "reviewed_combined_recovered": recall["combined_leakage_relevant"]["recovered_in_blocking_candidates"],
        "reviewed_combined_total": recall["combined_leakage_relevant"]["reviewed_total"],
        "reviewed_not_related_introduced": introduced("NOT_RELATED"),
        "reviewed_ambiguous_introduced": introduced("AMBIGUOUS"),
        "runtime_seconds": round(elapsed, 3),
        "graph_edge_count_at_threshold_0_30": graph["edge_count"],
        "graph_largest_component_at_threshold_0_30": graph["largest_component_size"],
        "graph_components_gt_5": int(graph.get("components_gt_5", 0)),
        "graph_components_gt_10": int(graph.get("components_gt_10", 0)),
    }


def exact_score_recall_audit(
    positives: pd.DataFrame,
    baseline_keys: set[tuple[str, str]],
    shingle_map: dict[int, set[str]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    idx_list = positives.index.tolist()
    n = len(idx_list)
    total_pairs = n * (n - 1) // 2

    score_ge_threshold = 0
    found_by_blocking = 0
    missed_rows: list[dict[str, Any]] = []
    missed_scores: list[float] = []

    start = time.perf_counter()
    for i in range(n):
        idx_a = idx_list[i]
        id_a = positives.loc[idx_a, "email_id"]
        src_a = positives.loc[idx_a, "source_dataset"]
        sh_a = shingle_map[idx_a]
        for j in range(i + 1, n):
            idx_b = idx_list[j]
            if positives.loc[idx_b, "source_dataset"] != src_a:
                continue
            sim = jaccard(sh_a, shingle_map[idx_b])
            if sim < FROZEN_THRESHOLD:
                continue
            score_ge_threshold += 1
            id_b = positives.loc[idx_b, "email_id"]
            key = canonical_pair_key(id_a, id_b)
            if key in baseline_keys:
                found_by_blocking += 1
            else:
                missed_scores.append(sim)
                if len(missed_rows) < 500:
                    missed_rows.append(
                        {
                            "email_id_a": id_a,
                            "email_id_b": id_b,
                            "jaccard_similarity": round(sim, 6),
                            "missed_by_baseline_blocking": True,
                        }
                    )

    elapsed = time.perf_counter() - start
    missed_n = score_ge_threshold - found_by_blocking
    summary = {
        "positive_universe_size": n,
        "within_source_unordered_pairs_compared": int(
            sum(
                len([b for b in idx_list[i + 1 :] if positives.loc[b, "source_dataset"] == positives.loc[idx_a, "source_dataset"]])
                for i, idx_a in enumerate(idx_list)
            )
        ),
        "total_within_source_pairs": int(total_pairs),
        "pairs_with_jaccard_ge_0_30": score_ge_threshold,
        "found_by_baseline_blocking": found_by_blocking,
        "missed_by_baseline_blocking": missed_n,
        "score_level_candidate_recall": round(found_by_blocking / score_ge_threshold, 6)
        if score_ge_threshold
        else None,
        "missed_score_min": round(min(missed_scores), 6) if missed_scores else None,
        "missed_score_median": round(float(pd.Series(missed_scores).median()), 6)
        if missed_scores
        else None,
        "missed_score_max": round(max(missed_scores), 6) if missed_scores else None,
        "runtime_seconds": round(elapsed, 3),
        "note": (
            "Exact within-source all-pairs oracle used as experiment-only diagnostic. "
            "Cross-source pairs excluded to mirror current candidate generation scope."
        ),
    }
    return pd.DataFrame(missed_rows), summary


def enhanced_graph_for_pairs(candidate_pairs: pd.DataFrame) -> dict[str, Any]:
    subset = candidate_pairs[candidate_pairs["jaccard_similarity"].astype(float) >= FROZEN_THRESHOLD]
    edges = [
        (str(r["email_id_a"]), str(r["email_id_b"]))
        for _, r in subset.iterrows()
    ]
    return enhanced_component_stats(edges)


def decide_candidate_generation_status(
    semantic_recall: dict[str, Any],
    failure_df: pd.DataFrame,
    variant_rows: list[dict[str, Any]],
    exact_summary: dict[str, Any],
) -> dict[str, Any]:
    blocking_misses = failure_df[failure_df["failure_type"] == "BLOCKING_MISS"]
    below_threshold = failure_df[failure_df["failure_type"] == "BELOW_THRESHOLD_RELATED_OR_STRONG"]

    strong_recall = semantic_recall["same_template_strong"]["reviewed_reference_candidate_recall"]
    combined_recall = semantic_recall["combined_leakage_relevant"]["reviewed_reference_candidate_recall"]
    score_recall = exact_summary.get("score_level_candidate_recall")

    baseline = next(r for r in variant_rows if r["variant_name"] == "baseline")
    best_extension = None
    for row in variant_rows:
        if row["variant_name"] == "baseline":
            continue
        if row["reviewed_combined_recovered"] <= baseline["reviewed_combined_recovered"]:
            continue
        growth = row["candidate_pair_count"] - baseline["candidate_pair_count"]
        if growth > 350:
            continue
        if row["reviewed_not_related_introduced"] > 0:
            continue
        if best_extension is None:
            best_extension = row
            continue
        if row["reviewed_combined_recovered"] > best_extension["reviewed_combined_recovered"]:
            best_extension = row
        elif row["reviewed_combined_recovered"] == best_extension["reviewed_combined_recovered"]:
            best_growth = best_extension["candidate_pair_count"] - baseline["candidate_pair_count"]
            if growth < best_growth:
                best_extension = row

    rationale: list[str] = []

    if strong_recall == 1.0 and len(blocking_misses) <= 3 and combined_recall >= 0.96875:
        if score_recall is not None and score_recall >= 0.95 and best_extension is None:
            status = "CANDIDATE_GENERATION_VALIDATED"
            recommended = "baseline_rare_shingle_blocking"
            rationale.append(
                "Baseline blocking recovers all reviewed SAME_TEMPLATE_STRONG pairs and "
                f"{semantic_recall['combined_leakage_relevant']['recovered_in_blocking_candidates']}/160 "
                "reviewed leakage-relevant pairs."
            )
            rationale.append(
                f"Score-level recall on exact within-source comparison is {score_recall:.1%} "
                "for pairs with Jaccard >= 0.30."
            )
            rationale.append(
                f"{len(below_threshold)} reviewed pairs are below the frozen 0.30 relationship "
                "threshold and are not blocking misses."
            )
        elif best_extension is not None:
            status = "CANDIDATE_GENERATION_EXTENSION_SUPPORTED"
            recommended = best_extension["variant_name"]
            rationale.append(
                "Baseline blocking is strong but does not recover all score-eligible reviewed "
                "leakage-relevant pairs."
            )
            rationale.append(
                f"Variant '{recommended}' recovers "
                f"{best_extension['reviewed_combined_recovered']}/160 reviewed leakage-relevant pairs "
                f"with +{best_extension['increase_over_baseline_600']} candidates."
            )
        else:
            status = "CANDIDATE_GENERATION_VALIDATED"
            recommended = "baseline_rare_shingle_blocking"
            rationale.append(
                "Baseline blocking achieves full reviewed STRONG recall and acceptable combined "
                "semantic recall; remaining gaps are primarily below-threshold RELATED pairs."
            )
    elif best_extension is not None:
        status = "CANDIDATE_GENERATION_EXTENSION_SUPPORTED"
        recommended = best_extension["variant_name"]
        rationale.append(
            f"Limited extension '{recommended}' materially improves reviewed-reference recall "
            "with controlled candidate growth."
        )
    else:
        status = "CANDIDATE_GENERATION_NOT_SUPPORTED"
        recommended = "none"
        rationale.append(
            "Neither baseline blocking nor evaluated simple extensions provide defensible reviewed "
            "and score-level recall for production leakage grouping."
        )

    if len(below_threshold):
        rationale.append(
            f"{len(below_threshold)} reviewed pairs are BELOW_THRESHOLD_RELATED_OR_STRONG "
            "(Jaccard < 0.30); these are not recoverable without changing the frozen threshold."
        )

    return {
        "decision_status": status,
        "recommended_candidate_mechanism": recommended,
        "blocking_miss_count": int(len(blocking_misses)),
        "below_threshold_count": int(len(below_threshold)),
        "reviewed_reference_semantic_recall": semantic_recall,
        "score_level_recall": exact_summary,
        "decision_rationale": " ".join(rationale),
        "frozen_relationship_threshold": FROZEN_THRESHOLD,
        "threshold_changed": False,
    }


def append_methodology_section(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## Candidate-generation recall audit" in existing:
        prefix = existing.split("## Candidate-generation recall audit")[0].rstrip()
    else:
        prefix = existing.rstrip()

    decision = summary["decision"]
    semantic = decision["reviewed_reference_semantic_recall"]["combined_leakage_relevant"]
    section = f"""
## Candidate-generation recall audit

Audit version: `{AUDIT_VERSION}`.

Frozen relationship threshold remains **0.30** (unchanged).

### Reviewed-reference candidate recall

| Scope | Recovered | Total | Recall |
|-------|----------:|------:|-------:|
| SAME_TEMPLATE_STRONG | {summary['decision']['reviewed_reference_semantic_recall']['same_template_strong']['recovered_in_blocking_candidates']} | 120 | {summary['decision']['reviewed_reference_semantic_recall']['same_template_strong']['reviewed_reference_candidate_recall']:.1%} |
| RELATED_TEMPLATE | {summary['decision']['reviewed_reference_semantic_recall']['related_template']['recovered_in_blocking_candidates']} | 40 | {summary['decision']['reviewed_reference_semantic_recall']['related_template']['reviewed_reference_candidate_recall']:.1%} |
| Combined leakage-relevant | {semantic['recovered_in_blocking_candidates']} | 160 | {semantic['reviewed_reference_candidate_recall']:.1%} |

Blocking misses: **{decision['blocking_miss_count']}**. Below-threshold reviewed pairs: **{decision['below_threshold_count']}**.

### Decision

Status: **{decision['decision_status']}**

Recommended mechanism: **{decision['recommended_candidate_mechanism']}**

{decision['decision_rationale']}

Score-level recall (exact within-source oracle, Jaccard >= 0.30): {summary['exact_score_recall_audit'].get('score_level_candidate_recall')}.
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def update_experiment_summary(project_root: Path, summary: dict[str, Any]) -> None:
    path = project_root / EXPERIMENT_SUMMARY_REL
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    decision = summary["decision"]
    experiment["experiment_version"] = "1.5.0"
    experiment["exp02_status"] = decision["decision_status"]
    experiment["threshold_selected"] = FROZEN_THRESHOLD
    experiment["candidate_generation_recall_audit"] = summary
    experiment["status_note"] = decision["decision_rationale"]
    experiment["remaining_work_before_corpus_v1"] = [
        "Construct production leakage groups using validated threshold 0.30 and approved candidate mechanism",
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    if decision["decision_status"] == "CANDIDATE_GENERATION_EXTENSION_SUPPORTED":
        experiment["remaining_work_before_corpus_v1"].insert(
            0,
            "Design controlled integration of supported candidate-generation extension before production grouping",
        )
    elif decision["decision_status"] == "CANDIDATE_GENERATION_NOT_SUPPORTED":
        experiment["remaining_work_before_corpus_v1"].insert(
            0,
            "Redesign candidate-generation mechanism; current blocking coverage is insufficient",
        )
    path.write_text(json.dumps(experiment, indent=2, ensure_ascii=True), encoding="utf-8")


def run_candidate_generation_recall_audit(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    frozen = verify_frozen_evidence(project_root)
    combined = load_combined_annotations(project_root)
    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    positives = select_provisional_positive_population(manifest)
    baseline_candidates = generate_positive_candidate_pairs(positives)
    baseline_keys = candidate_key_set(baseline_candidates)
    shingle_map, source_map = build_near_dup_shingle_map(positives)
    id_to_idx = {positives.loc[i, "email_id"]: i for i in positives.index.tolist()}

    semantic_recall = reviewed_reference_recall(combined, baseline_keys)
    failure_df = build_failure_analysis(
        combined, positives, baseline_keys, shingle_map, id_to_idx
    )
    failure_df.to_csv(project_root / FAILURE_ANALYSIS_REL, index=False)

    variants = [
        ("baseline", {}),
        ("relaxed_shared_2", {"min_shared_shingles": 2}),
        ("broader_rare_df_16", {"max_rare_df": 16}),
        ("relaxed_posting_24", {"max_posting_list": 24}),
        ("combined_relaxed", {"min_shared_shingles": 2, "max_rare_df": 16, "max_posting_list": 24}),
        ("subject_exact_blocking", {}),
    ]
    variant_rows = [
        evaluate_variant(name, positives, combined, baseline_keys, shingle_map, source_map, params)
        for name, params in variants
    ]
    pd.DataFrame(variant_rows).to_csv(project_root / VARIANT_EVAL_REL, index=False)

    exact_missed_df, exact_summary = exact_score_recall_audit(
        positives, baseline_keys, shingle_map
    )
    exact_missed_df.to_csv(project_root / EXACT_RECALL_REL, index=False)

    baseline_graph = enhanced_graph_for_pairs(baseline_candidates)
    extension_name = max(
        (r for r in variant_rows if r["variant_name"] != "baseline"),
        key=lambda r: r["reviewed_combined_recovered"],
        default=variant_rows[0],
    )
    extension_pairs, _ = generate_variant_pairs(
        positives,
        extension_name["variant_name"],
        shingle_map=shingle_map,
        source_map=source_map,
        params=extension_name.get("parameters") or None,
    )
    extension_graph = enhanced_graph_for_pairs(extension_pairs)

    decision = decide_candidate_generation_status(
        semantic_recall, failure_df, variant_rows, exact_summary
    )

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "audit_version": AUDIT_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "frozen_evidence": frozen,
        "frozen_relationship_threshold": FROZEN_THRESHOLD,
        "threshold_changed": False,
        "artifacts": {
            "failure_analysis_csv": FAILURE_ANALYSIS_REL,
            "variant_evaluation_csv": VARIANT_EVAL_REL,
            "exact_recall_audit_csv": EXACT_RECALL_REL,
            "recall_summary_json": RECALL_SUMMARY_REL,
        },
        "reviewed_reference_candidate_recall": semantic_recall,
        "failure_analysis_summary": {
            "blocking_miss_pair_ids": failure_df[failure_df["failure_type"] == "BLOCKING_MISS"]["pair_id"].tolist(),
            "below_threshold_pair_ids": failure_df[
                failure_df["failure_type"] == "BELOW_THRESHOLD_RELATED_OR_STRONG"
            ]["pair_id"].tolist(),
        },
        "exact_score_recall_audit": exact_summary,
        "variant_evaluation": variant_rows,
        "graph_diagnostics": {
            "baseline_at_0_30": baseline_graph,
            "best_extension_variant": extension_name["variant_name"],
            "best_extension_at_0_30": extension_graph,
        },
        "decision": decision,
        "exp02_status": decision["decision_status"],
    }

    (project_root / RECALL_SUMMARY_REL).write_text(
        json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    append_methodology_section(project_root, summary)
    update_experiment_summary(project_root, summary)
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_candidate_generation_recall_audit(root)
    print(
        json.dumps(
            {
                "exp02_status": result["exp02_status"],
                "decision": result["decision"]["decision_status"],
                "recommended": result["decision"]["recommended_candidate_mechanism"],
            },
            indent=2,
        )
    )
