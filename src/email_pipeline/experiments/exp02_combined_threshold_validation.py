"""EXP_EMAIL_02 — combined threshold validation using frozen reference annotations."""

from __future__ import annotations

import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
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
from email_pipeline.experiments.exp02_threshold_analysis import connected_component_stats

COMBINED_VALIDATION_VERSION = "exp02_combined_threshold_validation_v1"

PRIMARY_ANNOTATED_REL = f"{REPORT_DIR_REL}/pair_review_annotated_v1.csv"
NEGATIVE_ANNOTATED_REL = f"{REPORT_DIR_REL}/negative_control_pair_annotated_v1.csv"
NEGATIVE_SAMPLE_REL = f"{REPORT_DIR_REL}/negative_control_pair_sample.csv"

EXPECTED_PRIMARY_SHA256 = (
    "c5b607e295dd0487776c7ddc1bb042802e110c4cd22b4cf7aae853d7e89b9af2"
)
EXPECTED_NEGATIVE_ANNOTATED_SHA256 = (
    "d4abedf5cd42658fa4e1d38be52cfa45183b9d6a6dcb1f223440a3706e808d11"
)
EXPECTED_NEGATIVE_SAMPLE_SHA256 = (
    "b1f2ac9237e9e2413a3f010074b58ced413b2afdaec1fdedc389f27ac7a20b58"
)
DOCUMENTED_PRIOR_NEGATIVE_SAMPLE_SHA256 = (
    "a700e1252e826ac0e4d88c343fb0b7c50fa869a521337195b044ad13b5e9c8d6"
)

COMBINED_ANALYSIS_REL = f"{REPORT_DIR_REL}/combined_threshold_validation.csv"
AMBIGUOUS_DIAG_REL = f"{REPORT_DIR_REL}/ambiguous_threshold_diagnostics.csv"
FINAL_ASSESSMENT_REL = f"{REPORT_DIR_REL}/final_threshold_assessment.json"
COMBINED_GRAPH_DIAG_REL = f"{REPORT_DIR_REL}/combined_threshold_graph_diagnostics.csv"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"

BASE_THRESHOLDS = [
    0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35, 0.375, 0.40,
    0.45, 0.50, 0.60, 0.70, 0.80, 0.90,
]

EXPECTED_COMBINED_COUNTS = {
    "SAME_TEMPLATE_STRONG": 120,
    "RELATED_TEMPLATE": 40,
    "NOT_RELATED": 50,
    "AMBIGUOUS": 34,
    "TOTAL": 244,
}


def canonical_pair_key(record_a: str, record_b: str) -> tuple[str, str]:
    return tuple(sorted((str(record_a), str(record_b))))


def verify_frozen_reference_inputs(project_root: Path) -> dict[str, Any]:
    primary_path = project_root / PRIMARY_ANNOTATED_REL
    negative_path = project_root / NEGATIVE_ANNOTATED_REL
    negative_sample_path = project_root / NEGATIVE_SAMPLE_REL

    primary = pd.read_csv(primary_path)
    negative = pd.read_csv(negative_path)
    primary_sha = sha256_file(primary_path)
    negative_sha = sha256_file(negative_path)

    if len(primary) != 142 or primary["pair_id"].nunique() != 142:
        raise ValueError("Primary annotated reference integrity failure.")
    if len(negative) != 102 or negative["pair_id"].nunique() != 102:
        raise ValueError("Negative-control annotated reference integrity failure.")
    if primary_sha != EXPECTED_PRIMARY_SHA256:
        raise ValueError(f"Primary annotated SHA mismatch: {primary_sha}")
    if negative_sha != EXPECTED_NEGATIVE_ANNOTATED_SHA256:
        raise ValueError(f"Negative annotated SHA mismatch: {negative_sha}")

    primary_keys = {
        canonical_pair_key(r["record_a_id"], r["record_b_id"]) for _, r in primary.iterrows()
    }
    negative_keys = {
        canonical_pair_key(r["record_a_id"], r["record_b_id"]) for _, r in negative.iterrows()
    }
    overlap = len(primary_keys & negative_keys)
    if overlap != 0:
        raise ValueError(f"Reference-set overlap detected: {overlap}")

    primary_counts = primary["review_label"].value_counts().astype(int).to_dict()
    negative_counts = negative["review_label"].value_counts().astype(int).to_dict()
    combined_counts = {
        label: int(primary_counts.get(label, 0) + negative_counts.get(label, 0))
        for label in sorted(set(primary_counts) | set(negative_counts))
    }
    combined_counts["TOTAL"] = int(sum(combined_counts.values()))

    for label, expected in EXPECTED_COMBINED_COUNTS.items():
        if combined_counts.get(label, 0) != expected:
            raise ValueError(
                f"Combined label count mismatch for {label}: "
                f"expected {expected}, got {combined_counts.get(label, 0)}"
            )

    negative_sample_info: dict[str, Any] = {}
    if negative_sample_path.exists():
        negative_sample_info = {
            "path": NEGATIVE_SAMPLE_REL,
            "rows": int(len(pd.read_csv(negative_sample_path))),
            "sha256": sha256_file(negative_sample_path),
            "documented_prior_sha256": DOCUMENTED_PRIOR_NEGATIVE_SAMPLE_SHA256,
        }

    return {
        "primary_reference": {
            "path": PRIMARY_ANNOTATED_REL,
            "rows": 142,
            "sha256": primary_sha,
            "label_counts": {k: int(primary_counts.get(k, 0)) for k in sorted(primary_counts)},
        },
        "negative_control_reference": {
            "path": NEGATIVE_ANNOTATED_REL,
            "rows": 102,
            "sha256": negative_sha,
            "label_counts": {k: int(negative_counts.get(k, 0)) for k in sorted(negative_counts)},
        },
        "combined_label_counts": combined_counts,
        "reference_set_overlap": 0,
        "negative_control_sample_provenance": negative_sample_info,
    }


def load_combined_annotations(project_root: Path) -> pd.DataFrame:
    primary = pd.read_csv(project_root / PRIMARY_ANNOTATED_REL)
    negative = pd.read_csv(project_root / NEGATIVE_ANNOTATED_REL)
    combined = pd.concat([primary, negative], ignore_index=True)
    combined["reference_set"] = (
        ["primary_142"] * len(primary) + ["negative_control_102"] * len(negative)
    )
    combined["similarity_score"] = combined["similarity_score"].astype(float)
    return combined


def observed_breakpoints(combined: pd.DataFrame) -> list[float]:
    breakpoints: set[float] = set(BASE_THRESHOLDS)
    for label in ("SAME_TEMPLATE_STRONG", "NOT_RELATED", "RELATED_TEMPLATE"):
        subset = combined[combined["review_label"] == label]["similarity_score"]
        if len(subset):
            breakpoints.add(round(float(subset.min()) - 0.001, 6))
            breakpoints.add(round(float(subset.max()) + 0.001, 6))
            breakpoints.add(round(float(subset.median()), 6))
    ambiguous = combined[combined["review_label"] == "AMBIGUOUS"]["similarity_score"]
    if len(ambiguous):
        breakpoints.add(round(float(ambiguous.min()) - 0.001, 6))
        breakpoints.add(round(float(ambiguous.max()) + 0.001, 6))
    breakpoints.add(float(NEAR_DUP_CANDIDATE_MIN_JACCARD))
    return sorted(breakpoints)


def _binary_metrics(tp: int, fn: int, tn: int, fp: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is not None and recall is not None and (precision + recall):
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    specificity = tn / (tn + fp) if (tn + fp) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    fnr = fn / (fn + tp) if (fn + tp) else None
    return {
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
        "specificity": round(specificity, 6) if specificity is not None else None,
        "false_merge_rate_fpr": round(fpr, 6) if fpr is not None else None,
        "false_split_rate_fnr": round(fnr, 6) if fnr is not None else None,
    }


def build_combined_threshold_validation(combined: pd.DataFrame) -> pd.DataFrame:
    strong = combined[combined["review_label"] == "SAME_TEMPLATE_STRONG"]
    related = combined[combined["review_label"] == "RELATED_TEMPLATE"]
    not_related = combined[combined["review_label"] == "NOT_RELATED"]
    broad_pos = combined[combined["review_label"].isin(["SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE"])]

    thresholds = observed_breakpoints(combined)
    rows: list[dict[str, Any]] = []

    for threshold in thresholds:
        merged = lambda df: df["similarity_score"] >= threshold

        strict_tp = int(merged(strong).sum())
        strict_fn = int(len(strong) - strict_tp)
        strict_tn = int((~merged(not_related)).sum())
        strict_fp = int(merged(not_related).sum())
        strict = _binary_metrics(strict_tp, strict_fn, strict_tn, strict_fp)

        broad_tp = int(merged(broad_pos).sum())
        broad_fn = int(len(broad_pos) - broad_tp)
        broad_tn = strict_tn
        broad_fp = strict_fp
        broad = _binary_metrics(broad_tp, broad_fn, broad_tn, broad_fp)

        related_merged = int(merged(related).sum())
        related_not_merged = int(len(related) - related_merged)

        rows.append(
            {
                "threshold": threshold,
                "strict_positive_total": int(len(strong)),
                "strict_negative_total": int(len(not_related)),
                **{f"strict_{k}": v for k, v in strict.items()},
                "broad_positive_total": int(len(broad_pos)),
                "broad_negative_total": int(len(not_related)),
                **{f"broad_{k}": v for k, v in broad.items()},
                "related_template_total": int(len(related)),
                "related_template_merged": related_merged,
                "related_template_not_merged": related_not_merged,
                "related_template_retention": round(related_merged / len(related), 6)
                if len(related)
                else None,
            }
        )

    return pd.DataFrame(rows)


def build_ambiguous_diagnostics(combined: pd.DataFrame) -> pd.DataFrame:
    ambiguous = combined[combined["review_label"] == "AMBIGUOUS"].copy()
    thresholds = observed_breakpoints(combined)
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        merged = ambiguous[ambiguous["similarity_score"] >= threshold]
        rows.append(
            {
                "threshold": threshold,
                "ambiguous_total": int(len(ambiguous)),
                "ambiguous_merged": int(len(merged)),
                "ambiguous_not_merged": int(len(ambiguous) - len(merged)),
                "ambiguous_merge_rate": round(len(merged) / len(ambiguous), 6)
                if len(ambiguous)
                else None,
            }
        )
    return pd.DataFrame(rows)


def enhanced_component_stats(edges: list[tuple[str, str]]) -> dict[str, Any]:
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
            **connected_component_stats(edges),
            "components_gt_2": 0,
            "components_gt_5": 0,
            "components_gt_10": 0,
            "component_size_distribution": {},
            "mean_component_size": 0.0,
            "median_component_size": 0.0,
        }

    comp_sizes: Counter[int] = Counter()
    for node in nodes:
        comp_sizes[find(node)] += 1
    sizes = sorted(comp_sizes.values(), reverse=True)
    size_hist = Counter(sizes)
    return {
        **connected_component_stats(edges),
        "components_gt_2": int(sum(1 for s in sizes if s > 2)),
        "components_gt_5": int(sum(1 for s in sizes if s > 5)),
        "components_gt_10": int(sum(1 for s in sizes if s > 10)),
        "component_size_distribution": {str(k): int(v) for k, v in sorted(size_hist.items())},
        "mean_component_size": round(float(np.mean(sizes)), 4),
        "median_component_size": round(float(np.median(sizes)), 4),
        "top_component_sizes": sizes[:10],
    }


def build_graph_diagnostics(
    candidate_pairs: pd.DataFrame,
    thresholds: list[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        subset = candidate_pairs[candidate_pairs["jaccard_similarity"].astype(float) >= threshold]
        edges = [
            (str(row["email_id_a"]), str(row["email_id_b"]))
            for _, row in subset.iterrows()
        ]
        stats = enhanced_component_stats(edges)
        rows.append({"threshold": threshold, **stats})
    return pd.DataFrame(rows)


def assess_candidate_generation_recall(
    combined: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
) -> dict[str, Any]:
    candidate_keys = {
        canonical_pair_key(str(r["email_id_a"]), str(r["email_id_b"]))
        for _, r in candidate_pairs.iterrows()
    }

    related = combined[combined["review_label"] == "RELATED_TEMPLATE"]
    strong = combined[combined["review_label"] == "SAME_TEMPLATE_STRONG"]
    leakage_relevant = pd.concat([strong, related], ignore_index=True)

    def coverage(df: pd.DataFrame) -> dict[str, Any]:
        in_candidate = []
        below_floor = []
        for _, row in df.iterrows():
            key = canonical_pair_key(row["record_a_id"], row["record_b_id"])
            sim = float(row["similarity_score"])
            if key in candidate_keys:
                in_candidate.append(sim)
            elif sim < NEAR_DUP_CANDIDATE_MIN_JACCARD:
                below_floor.append(sim)
        return {
            "total": int(len(df)),
            "present_in_blocking_candidates": int(len(in_candidate)),
            "absent_below_candidate_floor_0_30": int(len(below_floor)),
            "absent_other": int(len(df) - len(in_candidate) - len(below_floor)),
        }

    if "negative_control_stratum" in related.columns:
        relaxed_related = related[related["negative_control_stratum"] == "relaxed_blocking_probe"]
    else:
        relaxed_related = related.iloc[0:0]
    relaxed_related_below_30 = relaxed_related[
        relaxed_related["similarity_score"].astype(float) < NEAR_DUP_CANDIDATE_MIN_JACCARD
    ]

    strong_below_30 = strong[strong["similarity_score"].astype(float) < NEAR_DUP_CANDIDATE_MIN_JACCARD]
    related_below_30 = related[related["similarity_score"].astype(float) < NEAR_DUP_CANDIDATE_MIN_JACCARD]

    blocking_coverage = coverage(leakage_relevant)
    audit_required = (
        blocking_coverage["absent_below_candidate_floor_0_30"] > 0
        or len(relaxed_related_below_30) > 0
        or blocking_coverage["present_in_blocking_candidates"] / max(1, blocking_coverage["total"]) < 0.85
    )

    return {
        "candidate_generation_floor_jaccard": NEAR_DUP_CANDIDATE_MIN_JACCARD,
        "blocking_candidate_pair_count": int(len(candidate_pairs)),
        "leakage_relevant_reviewed_pair_coverage": blocking_coverage,
        "same_template_strong_below_candidate_floor": {
            "count": int(len(strong_below_30)),
            "min_similarity": float(strong_below_30["similarity_score"].min())
            if len(strong_below_30)
            else None,
            "max_similarity": float(strong_below_30["similarity_score"].max())
            if len(strong_below_30)
            else None,
        },
        "related_template_below_candidate_floor": {
            "count": int(len(related_below_30)),
            "min_similarity": float(related_below_30["similarity_score"].min())
            if len(related_below_30)
            else None,
            "max_similarity": float(related_below_30["similarity_score"].max())
            if len(related_below_30)
            else None,
        },
        "relaxed_blocking_related_below_floor_count": int(len(relaxed_related_below_30)),
        "relaxed_blocking_related_below_floor_pair_ids": relaxed_related_below_30[
            "pair_id"
        ].tolist(),
        "implication": (
            "Reviewed leakage-relevant pairs exist below the current 0.30 candidate-generation floor "
            "or outside blocking-generated candidates. Threshold selection alone cannot recover these "
            "relationships without a candidate-generation recall audit or limited mechanism extension."
        ),
        "audit_required_before_production_grouping": audit_required,
    }


def _row_at_threshold(df: pd.DataFrame, threshold: float) -> pd.Series:
    match = df[np.isclose(df["threshold"].astype(float), threshold)]
    if len(match):
        return match.iloc[0]
    nearest = df.iloc[(df["threshold"].astype(float) - threshold).abs().argsort()[:1]]
    return nearest.iloc[0]


def _stability_score(df: pd.DataFrame, threshold: float) -> dict[str, float]:
    row = _row_at_threshold(df, threshold)
    idx = int(row.name)
    neighbours = df.iloc[max(0, idx - 1) : min(len(df), idx + 2)]
    if len(neighbours) < 2:
        return {"strict_recall_delta": 0.0, "fpr_delta": 0.0}
    recalls = neighbours["strict_recall"].astype(float)
    fprs = neighbours["strict_false_merge_rate_fpr"].fillna(0).astype(float)
    return {
        "strict_recall_delta": float(recalls.max() - recalls.min()),
        "fpr_delta": float(fprs.max() - fprs.min()),
    }


def select_threshold(
    validation_df: pd.DataFrame,
    ambiguous_df: pd.DataFrame,
    graph_df: pd.DataFrame,
    candidate_recall: dict[str, Any],
    combined: pd.DataFrame,
) -> dict[str, Any]:
    not_related_max = float(
        combined.loc[combined["review_label"] == "NOT_RELATED", "similarity_score"].max()
    )
    strong_min = float(
        combined.loc[combined["review_label"] == "SAME_TEMPLATE_STRONG", "similarity_score"].min()
    )

    zero_fpr = validation_df[
        validation_df["strict_false_merge_rate_fpr"].fillna(0).astype(float) <= 0.0
    ].copy()
    if zero_fpr.empty:
        zero_fpr = validation_df[
            validation_df["strict_false_merge_rate_fpr"].fillna(1).astype(float) <= 0.04
        ].copy()

    rationale_parts: list[str] = []
    selected_threshold: float | None = None
    decision_status = "THRESHOLD_NOT_SUPPORTED"

    if zero_fpr.empty:
        rationale_parts.append(
            "No candidate threshold achieved acceptable false-merge behaviour on reviewed NOT_RELATED pairs."
        )
    else:
        max_strict_recall = float(zero_fpr["strict_recall"].max())
        recall_safe = zero_fpr[
            np.isclose(zero_fpr["strict_recall"].astype(float), max_strict_recall)
        ].copy()

        floor_aligned = recall_safe[
            recall_safe["threshold"].astype(float) >= NEAR_DUP_CANDIDATE_MIN_JACCARD
        ]
        if len(floor_aligned):
            candidates = floor_aligned.sort_values("threshold", ascending=False)
            rationale_parts.append(
                f"Among false-merge-safe thresholds, {NEAR_DUP_CANDIDATE_MIN_JACCARD:.2f} "
                "aligns with the current candidate-generation floor while retaining all reviewed "
                "SAME_TEMPLATE_STRONG pairs."
            )
        else:
            candidates = recall_safe.sort_values(
                ["strict_recall", "related_template_retention", "threshold"],
                ascending=[False, False, True],
            )
            rationale_parts.append(
                "No false-merge-safe threshold at or above the candidate-generation floor retains "
                "all reviewed SAME_TEMPLATE_STRONG pairs; the lowest safe threshold is documented."
            )

        best = candidates.iloc[0]
        selected_threshold = float(best["threshold"])

        floor_row = recall_safe[
            np.isclose(
                recall_safe["threshold"].astype(float),
                NEAR_DUP_CANDIDATE_MIN_JACCARD,
            )
        ]
        if len(floor_row):
            floor_candidate = floor_row.iloc[0]
            if (
                int(floor_candidate["strict_tp"]) == int(best["strict_tp"])
                and int(floor_candidate["strict_fp"]) == int(best["strict_fp"])
            ):
                selected_threshold = float(NEAR_DUP_CANDIDATE_MIN_JACCARD)
                best = floor_candidate

        stability = _stability_score(validation_df, selected_threshold)
        amb = _row_at_threshold(ambiguous_df, selected_threshold)
        graph = _row_at_threshold(graph_df, selected_threshold)

        rationale_parts.extend(
            [
                f"Reviewed NOT_RELATED pairs span similarity <= {not_related_max:.3f}; "
                f"reviewed SAME_TEMPLATE_STRONG minimum={strong_min:.3f}.",
                f"At threshold {selected_threshold:.3f}: strict recall={float(best['strict_recall']):.3f}, "
                f"false-split rate={float(best['strict_false_split_rate_fnr']):.3f}, "
                f"false-merge rate={float(best['strict_false_merge_rate_fpr']):.3f}.",
                f"Broad leakage recall={float(best['broad_recall']):.3f}; "
                f"related-template retention={float(best['related_template_retention']):.3f}.",
                f"Ambiguous merge rate={float(amb['ambiguous_merge_rate']):.3f} "
                f"({int(amb['ambiguous_merged'])}/{int(amb['ambiguous_total'])} pairs).",
                f"Local stability: strict-recall delta={stability['strict_recall_delta']:.3f}, "
                f"FPR delta={stability['fpr_delta']:.3f}.",
                f"Graph at threshold: {int(graph['edge_count'])} edges, "
                f"largest component={int(graph['largest_component_size'])}.",
            ]
        )

        if float(amb["ambiguous_merge_rate"]) >= 0.50:
            rationale_parts.append(
                "A substantial fraction of ambiguous reviewed pairs would merge at this threshold; "
                "residual template-identity uncertainty remains documented."
            )

        if candidate_recall["audit_required_before_production_grouping"]:
            decision_status = "CANDIDATE_GENERATION_RECALL_AUDIT_REQUIRED"
            rationale_parts.append(
                "Reviewed leakage-relevant pairs exist below the 0.30 blocking floor or outside "
                "blocking-generated candidates (including relaxed-blocking RELATED_TEMPLATE probes). "
                "The relationship threshold is supported by combined reference evidence, but production "
                "grouping requires candidate-generation recall audit before integration."
            )
        elif float(best["strict_recall"]) >= 0.70 and float(amb["ambiguous_merge_rate"]) <= 0.45:
            decision_status = "THRESHOLD_VALIDATED"
        else:
            decision_status = "THRESHOLD_NOT_SUPPORTED"
            selected_threshold = None
            rationale_parts.append(
                "Threshold trade-offs do not meet combined validation acceptance criteria; "
                "no final threshold is frozen."
            )

    return {
        "decision_status": decision_status,
        "final_threshold_selected": selected_threshold is not None,
        "final_threshold": selected_threshold,
        "decision_rationale": " ".join(rationale_parts),
        "not_related_similarity_max": not_related_max,
        "same_template_strong_similarity_min": strong_min,
        "candidate_floor_jaccard": NEAR_DUP_CANDIDATE_MIN_JACCARD,
        "selection_criteria": {
            "prioritize_false_merge_control": True,
            "prefer_candidate_floor_alignment_when_equivalent": True,
            "do_not_optimize_f1_alone": True,
            "reference_sets_not_population_random_sample": True,
        },
    }


def append_methodology_section(project_root: Path, assessment: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## Combined threshold validation stage" in existing:
        prefix = existing.split("## Combined threshold validation stage")[0].rstrip()
    else:
        prefix = existing.rstrip()

    decision = assessment["threshold_decision"]
    counts = assessment["combined_label_counts"]
    section = f"""
## Combined threshold validation stage

Combined validation version: `{COMBINED_VALIDATION_VERSION}`.

Frozen primary (`pair_review_annotated_v1.csv`, 142 rows) and negative-control
(`negative_control_pair_annotated_v1.csv`, 102 rows) reference annotations were evaluated jointly.
`AMBIGUOUS` pairs (n={counts['AMBIGUOUS']}) were excluded from binary scoring and analysed separately.

### Reference-set counts

| Label | Count |
|-------|------:|
| SAME_TEMPLATE_STRONG | {counts['SAME_TEMPLATE_STRONG']} |
| RELATED_TEMPLATE | {counts['RELATED_TEMPLATE']} |
| NOT_RELATED | {counts['NOT_RELATED']} |
| AMBIGUOUS | {counts['AMBIGUOUS']} |
| **Total** | **{counts['TOTAL']}** |

The combined 244-pair evidence is **not** a random sample of all positive-email pairs.
Threshold selection emphasised false-merge control, same-template retention, related-template
behaviour, ambiguous-pair uncertainty, and graph chaining — not overall accuracy alone.

### Decision

Status: **{decision['decision_status']}**

Final threshold: **{decision['final_threshold'] if decision['final_threshold'] is not None else 'not selected'}**

{decision['decision_rationale']}

Negative-control sample provenance: on-disk SHA `{assessment['frozen_inputs']['negative_control_sample_provenance'].get('sha256', 'n/a')}` differs from earlier documented SHA `{DOCUMENTED_PRIOR_NEGATIVE_SAMPLE_SHA256}`; the frozen sample was preserved without regeneration.

### Remaining step

If status is `THRESHOLD_VALIDATED`, integrate only after Notebook 02 system-artifact review and Corpus v1 design.
If status is `CANDIDATE_GENERATION_RECALL_AUDIT_REQUIRED`, complete recall audit before production leakage grouping.
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def update_experiment_summary(project_root: Path, assessment: dict[str, Any]) -> None:
    path = project_root / EXPERIMENT_SUMMARY_REL
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    decision = assessment["threshold_decision"]
    experiment["experiment_version"] = "1.4.0"
    experiment["exp02_status"] = decision["decision_status"]
    experiment["threshold_selected"] = decision["final_threshold"]
    experiment["combined_threshold_validation_stage"] = assessment
    experiment["status_note"] = decision["decision_rationale"]
    remaining = [
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    if decision["decision_status"] == "CANDIDATE_GENERATION_RECALL_AUDIT_REQUIRED":
        remaining.insert(
            0,
            "Complete candidate-generation recall audit / limited mechanism extension before production grouping",
        )
    elif decision["decision_status"] == "THRESHOLD_VALIDATED":
        remaining.insert(0, "Integrate validated threshold into production preprocessing only after Corpus v1 design")
    else:
        remaining.insert(0, "Redesign reference sampling or similarity mechanism; threshold not supported")
    experiment["remaining_work_before_corpus_v1"] = remaining
    path.write_text(json.dumps(experiment, indent=2, ensure_ascii=True), encoding="utf-8")


def run_combined_threshold_validation(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    frozen = verify_frozen_reference_inputs(project_root)
    verify_working_manifest(project_root)

    combined = load_combined_annotations(project_root)
    validation_df = build_combined_threshold_validation(combined)
    ambiguous_df = build_ambiguous_diagnostics(combined)

    manifest = pd.read_csv(project_root / WORKING_MANIFEST_REL, low_memory=False)
    positives = select_provisional_positive_population(manifest)
    candidate_pairs = generate_positive_candidate_pairs(positives)

    thresholds = sorted(validation_df["threshold"].astype(float).unique().tolist())
    graph_df = build_graph_diagnostics(candidate_pairs, thresholds)
    candidate_recall = assess_candidate_generation_recall(combined, candidate_pairs)

    validation_df.to_csv(project_root / COMBINED_ANALYSIS_REL, index=False)
    ambiguous_df.to_csv(project_root / AMBIGUOUS_DIAG_REL, index=False)
    graph_df.to_csv(project_root / COMBINED_GRAPH_DIAG_REL, index=False)

    threshold_decision = select_threshold(
        validation_df, ambiguous_df, graph_df, candidate_recall, combined
    )

    selected = threshold_decision["final_threshold"]
    strict_at_selected = (
        _row_at_threshold(validation_df, selected).to_dict()
        if selected is not None
        else None
    )
    broad_at_selected = strict_at_selected
    amb_at_selected = (
        _row_at_threshold(ambiguous_df, selected).to_dict()
        if selected is not None
        else None
    )
    graph_at_selected = (
        _row_at_threshold(graph_df, selected).to_dict()
        if selected is not None
        else None
    )

    assessment: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "combined_validation_version": COMBINED_VALIDATION_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "frozen_inputs": frozen,
        "combined_label_counts": frozen["combined_label_counts"],
        "reference_set_limitation": (
            "The 142-pair primary sample is candidate-oriented; the 102-pair negative-control sample "
            "is false-merge-oriented. Combined metrics are descriptive for threshold validation, not "
            "estimates of natural pair prevalence."
        ),
        "candidate_thresholds_evaluated": thresholds,
        "artifacts": {
            "combined_threshold_validation_csv": COMBINED_ANALYSIS_REL,
            "ambiguous_threshold_diagnostics_csv": AMBIGUOUS_DIAG_REL,
            "combined_threshold_graph_diagnostics_csv": COMBINED_GRAPH_DIAG_REL,
        },
        "target_a_strict_template": {
            "positive_label": "SAME_TEMPLATE_STRONG",
            "negative_label": "NOT_RELATED",
            "table_path": COMBINED_ANALYSIS_REL,
            "metrics_at_selected_threshold": strict_at_selected,
        },
        "target_b_broad_leakage": {
            "positive_labels": ["SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE"],
            "negative_label": "NOT_RELATED",
            "table_path": COMBINED_ANALYSIS_REL,
            "metrics_at_selected_threshold": broad_at_selected,
        },
        "ambiguous_pair_analysis": {
            "total_ambiguous": int(
                combined[combined["review_label"] == "AMBIGUOUS"].shape[0]
            ),
            "table_path": AMBIGUOUS_DIAG_REL,
            "metrics_at_selected_threshold": amb_at_selected,
        },
        "candidate_generation_recall": candidate_recall,
        "graph_chaining_diagnostics": {
            "table_path": COMBINED_GRAPH_DIAG_REL,
            "positive_universe_size": int(len(positives)),
            "metrics_at_selected_threshold": graph_at_selected,
        },
        "threshold_decision": threshold_decision,
        "exp02_status": threshold_decision["decision_status"],
    }

    (project_root / FINAL_ASSESSMENT_REL).write_text(
        json.dumps(assessment, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    append_methodology_section(project_root, assessment)
    update_experiment_summary(project_root, assessment)
    return assessment


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_combined_threshold_validation(root)
    print(
        json.dumps(
            {
                "exp02_status": result["exp02_status"],
                "final_threshold": result["threshold_decision"]["final_threshold"],
                "decision_status": result["threshold_decision"]["decision_status"],
            },
            indent=2,
        )
    )
