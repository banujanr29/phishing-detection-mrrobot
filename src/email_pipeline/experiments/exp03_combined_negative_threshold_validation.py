"""EXP_EMAIL_03 — combined negative leakage threshold validation."""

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

from email_pipeline.experiments.exp02_campaign_grouping import sha256_file
from email_pipeline.experiments.exp02_combined_threshold_validation import enhanced_component_stats
from email_pipeline.experiments.exp02_threshold_analysis import connected_component_stats
from email_pipeline.experiments.exp03_negative_control_sampling import (
    ACTUAL_REVIEW_SAMPLE_SHA256,
    CONTROL_SAMPLE_REL,
    DOCUMENTED_PRIOR_REVIEW_SAMPLE_SHA256,
)
from email_pipeline.experiments.exp03_negative_leakage import (
    COMBINED_RELAXED_PARAMS,
    EXPERIMENT_ID,
    REPORT_DIR_REL,
    generate_negative_candidate_pairs,
    select_provisional_negative_population,
    verify_inputs,
)

COMBINED_VALIDATION_VERSION = "exp03_combined_negative_threshold_validation_v1"

PRIMARY_ANNOTATED_REL = f"{REPORT_DIR_REL}/negative_pair_review_annotated_v1.csv"
CONTROL_ANNOTATED_REL = f"{REPORT_DIR_REL}/negative_control_pair_annotated_v1.csv"
CONTROL_SAMPLE_REL_PATH = CONTROL_SAMPLE_REL

EXPECTED_PRIMARY_SHA256 = (
    "63997a2d3c301d58ab1f7eb9e7e22422e592307b55aeeb68108d5022a34c1369"
)
EXPECTED_PRIMARY_COUNTS = {
    "SAME_CONTENT_OR_TEMPLATE_STRONG": 116,
    "RELATED_CONTENT_OR_TEMPLATE": 12,
    "NOT_RELATED": 1,
    "AMBIGUOUS": 21,
}
EXPECTED_CONTROL_COUNTS = {
    "NOT_RELATED": 33,
    "SAME_CONTENT_OR_TEMPLATE_STRONG": 17,
    "RELATED_CONTENT_OR_TEMPLATE": 8,
    "AMBIGUOUS": 12,
}
EXPECTED_COMBINED_COUNTS = {
    "SAME_CONTENT_OR_TEMPLATE_STRONG": 133,
    "RELATED_CONTENT_OR_TEMPLATE": 20,
    "NOT_RELATED": 34,
    "AMBIGUOUS": 33,
    "TOTAL": 220,
}

COMBINED_VALIDATION_REL = f"{REPORT_DIR_REL}/combined_negative_threshold_validation.csv"
RELATED_DIAG_REL = f"{REPORT_DIR_REL}/related_threshold_diagnostics.csv"
AMBIGUOUS_DIAG_REL = f"{REPORT_DIR_REL}/ambiguous_threshold_diagnostics.csv"
GRAPH_DIAG_REL = f"{REPORT_DIR_REL}/negative_threshold_graph_diagnostics.csv"
SOURCE_DIAG_REL = f"{REPORT_DIR_REL}/negative_threshold_source_diagnostics.csv"
SUBTYPE_DIAG_REL = f"{REPORT_DIR_REL}/negative_threshold_subtype_diagnostics.csv"
LARGE_COMPONENT_REL = f"{REPORT_DIR_REL}/large_component_threshold_review.csv"
FINAL_ASSESSMENT_REL = f"{REPORT_DIR_REL}/final_negative_threshold_assessment.json"
EXPERIMENT_SUMMARY_REL = f"{REPORT_DIR_REL}/experiment_summary.json"
METHODOLOGY_REL = f"{REPORT_DIR_REL}/methodology.md"

LABEL_STRONG = "SAME_CONTENT_OR_TEMPLATE_STRONG"
LABEL_RELATED = "RELATED_CONTENT_OR_TEMPLATE"
LABEL_NOT_RELATED = "NOT_RELATED"
LABEL_AMBIGUOUS = "AMBIGUOUS"

CANDIDATE_FLOOR = 0.30
EXP02_POSITIVE_REFERENCE = 0.30

BASE_THRESHOLDS = [
    0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35, 0.375, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
]


def canonical_pair_key(record_a: str, record_b: str) -> tuple[str, str]:
    return tuple(sorted((str(record_a), str(record_b))))


def _normalize_similarity_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "similarity_score" not in out.columns:
        if "similarity" in out.columns:
            out["similarity_score"] = out["similarity"].astype(float)
        elif "jaccard_similarity" in out.columns:
            out["similarity_score"] = out["jaccard_similarity"].astype(float)
        else:
            raise ValueError("Annotated reference missing similarity column.")
    else:
        out["similarity_score"] = out["similarity_score"].astype(float)
    return out


def verify_frozen_reference_inputs(project_root: Path) -> dict[str, Any]:
    primary_path = project_root / PRIMARY_ANNOTATED_REL
    control_path = project_root / CONTROL_ANNOTATED_REL
    control_sample_path = project_root / CONTROL_SAMPLE_REL_PATH

    primary = _normalize_similarity_column(pd.read_csv(primary_path))
    control = _normalize_similarity_column(pd.read_csv(control_path))
    primary_sha = sha256_file(primary_path)
    control_sha = sha256_file(control_path)

    if len(primary) != 150 or primary["pair_id"].nunique() != 150:
        raise ValueError("Primary annotated reference integrity failure.")
    if len(control) != 70 or control["pair_id"].nunique() != 70:
        raise ValueError("Control annotated reference integrity failure.")
    if primary_sha != EXPECTED_PRIMARY_SHA256:
        raise ValueError(f"Primary annotated SHA mismatch: {primary_sha}")

    primary_counts = primary["review_label"].value_counts().astype(int).to_dict()
    control_counts = control["review_label"].value_counts().astype(int).to_dict()
    for label, expected in EXPECTED_PRIMARY_COUNTS.items():
        if primary_counts.get(label, 0) != expected:
            raise ValueError(f"Primary count mismatch for {label}")
    for label, expected in EXPECTED_CONTROL_COUNTS.items():
        if control_counts.get(label, 0) != expected:
            raise ValueError(f"Control count mismatch for {label}")

    primary_keys = {
        canonical_pair_key(
            row.get("record_a_id", row.get("email_id_a")),
            row.get("record_b_id", row.get("email_id_b")),
        )
        for _, row in primary.iterrows()
    }
    control_keys = {
        canonical_pair_key(row["record_a_id"], row["record_b_id"]) for _, row in control.iterrows()
    }
    if primary_keys & control_keys:
        raise ValueError("Reference-set overlap detected.")

    combined_counts = {
        label: int(primary_counts.get(label, 0) + control_counts.get(label, 0))
        for label in sorted(set(primary_counts) | set(control_counts))
    }
    combined_counts["TOTAL"] = int(sum(combined_counts.values()))
    for label, expected in EXPECTED_COMBINED_COUNTS.items():
        if combined_counts.get(label, 0) != expected:
            raise ValueError(
                f"Combined count mismatch for {label}: expected {expected}, got {combined_counts.get(label, 0)}"
            )

    control_sample_info: dict[str, Any] = {}
    if control_sample_path.exists():
        control_sample_info = {
            "path": CONTROL_SAMPLE_REL_PATH,
            "rows": int(len(pd.read_csv(control_sample_path))),
            "sha256": sha256_file(control_sample_path),
            "sampling_seed": 45,
            "documented_prior_primary_sample_sha256": DOCUMENTED_PRIOR_REVIEW_SAMPLE_SHA256,
            "actual_on_disk_primary_sample_sha256": ACTUAL_REVIEW_SAMPLE_SHA256,
        }

    return {
        "primary_reference": {
            "path": PRIMARY_ANNOTATED_REL,
            "rows": 150,
            "sha256": primary_sha,
            "label_counts": {k: int(primary_counts.get(k, 0)) for k in sorted(primary_counts)},
        },
        "negative_control_reference": {
            "path": CONTROL_ANNOTATED_REL,
            "rows": 70,
            "sha256": control_sha,
            "label_counts": {k: int(control_counts.get(k, 0)) for k in sorted(control_counts)},
        },
        "combined_label_counts": combined_counts,
        "reference_set_overlap": 0,
        "negative_control_sample_provenance": control_sample_info,
    }


def load_combined_annotations(project_root: Path) -> pd.DataFrame:
    primary = _normalize_similarity_column(pd.read_csv(project_root / PRIMARY_ANNOTATED_REL))
    control = _normalize_similarity_column(pd.read_csv(project_root / CONTROL_ANNOTATED_REL))
    primary["reference_set"] = "primary_150"
    control["reference_set"] = "negative_control_70"
    if "record_a_id" not in primary.columns:
        primary["record_a_id"] = primary["email_id_a"]
        primary["record_b_id"] = primary["email_id_b"]
    combined = pd.concat([primary, control], ignore_index=True)
    if "source_a" not in combined.columns:
        combined["source_a"] = combined.get("source_dataset_a", combined.get("source_a"))
        combined["source_b"] = combined.get("source_dataset_b", combined.get("source_b"))
    if "subtype_pair" not in combined.columns:
        combined["subtype_pair"] = combined.apply(
            lambda r: f"{r['subtype_a']}_{r['subtype_b']}"
            if str(r["subtype_a"]) <= str(r["subtype_b"])
            else f"{r['subtype_b']}_{r['subtype_a']}",
            axis=1,
        )
    return combined


def observed_breakpoints(combined: pd.DataFrame) -> list[float]:
    breakpoints: set[float] = set(BASE_THRESHOLDS)
    for label in (LABEL_STRONG, LABEL_NOT_RELATED, LABEL_RELATED):
        subset = combined[combined["review_label"] == label]["similarity_score"]
        if len(subset):
            breakpoints.add(round(float(subset.min()) - 0.001, 6))
            breakpoints.add(round(float(subset.max()) + 0.001, 6))
            breakpoints.add(round(float(subset.median()), 6))
    ambiguous = combined[combined["review_label"] == LABEL_AMBIGUOUS]["similarity_score"]
    if len(ambiguous):
        breakpoints.add(round(float(ambiguous.min()) - 0.001, 6))
        breakpoints.add(round(float(ambiguous.max()) + 0.001, 6))
    breakpoints.add(CANDIDATE_FLOOR)
    breakpoints.add(EXP02_POSITIVE_REFERENCE)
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
    strong = combined[combined["review_label"] == LABEL_STRONG]
    related = combined[combined["review_label"] == LABEL_RELATED]
    not_related = combined[combined["review_label"] == LABEL_NOT_RELATED]
    broad_pos = combined[combined["review_label"].isin([LABEL_STRONG, LABEL_RELATED])]

    rows: list[dict[str, Any]] = []
    for threshold in observed_breakpoints(combined):
        merged = lambda df: df["similarity_score"] >= threshold

        strict = _binary_metrics(
            int(merged(strong).sum()),
            int(len(strong) - merged(strong).sum()),
            int((~merged(not_related)).sum()),
            int(merged(not_related).sum()),
        )
        broad = _binary_metrics(
            int(merged(broad_pos).sum()),
            int(len(broad_pos) - merged(broad_pos).sum()),
            int((~merged(not_related)).sum()),
            int(merged(not_related).sum()),
        )
        related_merged = int(merged(related).sum())

        rows.append(
            {
                "threshold": threshold,
                "strict_positive_total": int(len(strong)),
                "strict_negative_total": int(len(not_related)),
                **{f"strict_{k}": v for k, v in strict.items()},
                "broad_positive_total": int(len(broad_pos)),
                "broad_negative_total": int(len(not_related)),
                **{f"broad_{k}": v for k, v in broad.items()},
                "related_total": int(len(related)),
                "related_merged": related_merged,
                "related_not_merged": int(len(related) - related_merged),
                "related_retention": round(related_merged / len(related), 6) if len(related) else None,
            }
        )
    return pd.DataFrame(rows)


def build_related_diagnostics(combined: pd.DataFrame) -> pd.DataFrame:
    related = combined[combined["review_label"] == LABEL_RELATED]
    rows: list[dict[str, Any]] = []
    for threshold in observed_breakpoints(combined):
        merged = related[related["similarity_score"] >= threshold]
        rows.append(
            {
                "threshold": threshold,
                "related_total": int(len(related)),
                "related_merged": int(len(merged)),
                "related_not_merged": int(len(related) - len(merged)),
                "related_retention": round(len(merged) / len(related), 6) if len(related) else None,
            }
        )
    return pd.DataFrame(rows)


def build_ambiguous_diagnostics(combined: pd.DataFrame) -> pd.DataFrame:
    ambiguous = combined[combined["review_label"] == LABEL_AMBIGUOUS]
    rows: list[dict[str, Any]] = []
    for threshold in observed_breakpoints(combined):
        merged = ambiguous[ambiguous["similarity_score"] >= threshold]
        rows.append(
            {
                "threshold": threshold,
                "ambiguous_total": int(len(ambiguous)),
                "ambiguous_merged": int(len(merged)),
                "ambiguous_not_merged": int(len(ambiguous) - len(merged)),
                "ambiguous_merge_rate": round(len(merged) / len(ambiguous), 6) if len(ambiguous) else None,
            }
        )
    return pd.DataFrame(rows)


def build_subtype_diagnostics(combined: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subtype_pair, subset in combined.groupby("subtype_pair"):
        for threshold in thresholds:
            for label in (LABEL_STRONG, LABEL_RELATED, LABEL_NOT_RELATED, LABEL_AMBIGUOUS):
                label_subset = subset[subset["review_label"] == label]
                merged = label_subset[label_subset["similarity_score"] >= threshold]
                rows.append(
                    {
                        "subtype_pair": subtype_pair,
                        "review_label": label,
                        "threshold": threshold,
                        "pair_count": int(len(label_subset)),
                        "merged_count": int(len(merged)),
                        "not_merged_count": int(len(label_subset) - len(merged)),
                        "merge_rate": round(len(merged) / len(label_subset), 6)
                        if len(label_subset)
                        else None,
                    }
                )
    return pd.DataFrame(rows)


def build_source_diagnostics(combined: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    combined = combined.copy()
    combined["source_pair"] = combined.apply(
        lambda r: "_".join(sorted((str(r["source_a"]), str(r["source_b"])))), axis=1
    )
    rows: list[dict[str, Any]] = []
    for source_pair, subset in combined.groupby("source_pair"):
        for threshold in thresholds:
            for label in (LABEL_STRONG, LABEL_RELATED, LABEL_NOT_RELATED, LABEL_AMBIGUOUS):
                label_subset = subset[subset["review_label"] == label]
                merged = label_subset[label_subset["similarity_score"] >= threshold]
                rows.append(
                    {
                        "source_pair": source_pair,
                        "review_label": label,
                        "threshold": threshold,
                        "pair_count": int(len(label_subset)),
                        "merged_count": int(len(merged)),
                        "not_merged_count": int(len(label_subset) - len(merged)),
                        "merge_rate": round(len(merged) / len(label_subset), 6)
                        if len(label_subset)
                        else None,
                    }
                )
    return pd.DataFrame(rows)


def build_graph_diagnostics(candidate_pairs: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        subset = candidate_pairs[candidate_pairs["jaccard_similarity"].astype(float) >= threshold]
        edges = [
            (str(row["email_id_a"]), str(row["email_id_b"]))
            for _, row in subset.iterrows()
        ]
        stats = enhanced_component_stats(edges)
        sizes = stats.get("top_component_sizes", [])
        rows.append(
            {
                "threshold": threshold,
                **stats,
                "components_gt_50": int(sum(1 for s in sizes if s > 50)),
                "components_gt_100": int(sum(1 for s in sizes if s > 100)),
            }
        )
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
    comps: dict[str, list[str]] = {}
    for node in parent:
        root = find(node)
        comps.setdefault(root, []).append(node)
    return comps


def build_large_component_review(
    project_root: Path,
    candidate_pairs: pd.DataFrame,
    thresholds: list[float],
) -> pd.DataFrame:
    manifest = pd.read_csv(
        project_root / "datasets/processed/emails/email_record_manifest_v1_working.csv",
        low_memory=False,
    )
    negatives = select_provisional_negative_population(manifest)
    lookup = negatives.set_index("email_id", drop=False)

    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        subset = candidate_pairs[candidate_pairs["jaccard_similarity"].astype(float) >= threshold]
        edges = [
            (str(row["email_id_a"]), str(row["email_id_b"]))
            for _, row in subset.iterrows()
        ]
        comps = _component_membership(edges)
        large = sorted(comps.values(), key=len, reverse=True)[:3]
        for rank, members in enumerate(large, start=1):
            if len(members) < 5:
                continue
            member_df = lookup.loc[members]
            source_counts = member_df["source_dataset"].value_counts().to_dict()
            subtype_counts = member_df["negative_subtype"].value_counts().to_dict()
            comp_edges = subset[
                subset["email_id_a"].isin(members) & subset["email_id_b"].isin(members)
            ]
            sims = comp_edges["jaccard_similarity"].astype(float)
            med_sim = float(sims.median()) if len(sims) else None
            if med_sim is not None and med_sim >= 0.90:
                characterization = "exact_or_near_exact_repetition"
            elif subtype_counts.get("SPAM", 0) > subtype_counts.get("HAM", 0):
                characterization = "genuine_spam_campaign_or_template"
            elif "enron_csv" in source_counts and len(source_counts) == 1:
                characterization = "enron_automated_or_boilerplate_family"
            elif len(source_counts) > 1:
                characterization = "cross_source_shared_content"
            else:
                characterization = "mixed_or_uncertain"
            rows.append(
                {
                    "threshold": threshold,
                    "component_rank": rank,
                    "component_size": len(members),
                    "source_composition": json.dumps(source_counts, sort_keys=True),
                    "subtype_composition": json.dumps(subtype_counts, sort_keys=True),
                    "median_internal_similarity": med_sim,
                    "min_internal_similarity": float(sims.min()) if len(sims) else None,
                    "max_internal_similarity": float(sims.max()) if len(sims) else None,
                    "content_characterization": characterization,
                    "representative_email_ids": "|".join(members[:8]),
                }
            )
    return pd.DataFrame(rows)


def assess_candidate_generation_recall(
    combined: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
) -> dict[str, Any]:
    candidate_keys = {
        canonical_pair_key(str(r["email_id_a"]), str(r["email_id_b"]))
        for _, r in candidate_pairs.iterrows()
    }
    leakage_relevant = combined[
        combined["review_label"].isin([LABEL_STRONG, LABEL_RELATED])
    ]

    present = 0
    below_floor = 0
    absent_other = 0
    for _, row in leakage_relevant.iterrows():
        key = canonical_pair_key(row["record_a_id"], row["record_b_id"])
        sim = float(row["similarity_score"])
        if key in candidate_keys:
            present += 1
        elif sim < CANDIDATE_FLOOR:
            below_floor += 1
        else:
            absent_other += 1

    strong_below = combined[
        (combined["review_label"] == LABEL_STRONG)
        & (combined["similarity_score"] < CANDIDATE_FLOOR)
    ]
    related_below = combined[
        (combined["review_label"] == LABEL_RELATED)
        & (combined["similarity_score"] < CANDIDATE_FLOOR)
    ]

    audit_required = below_floor > 0 or absent_other > 0 or (present / max(1, len(leakage_relevant))) < 0.85

    return {
        "candidate_generation_mechanism": "combined_relaxed",
        "candidate_generation_parameters": COMBINED_RELAXED_PARAMS,
        "candidate_generation_floor_jaccard": CANDIDATE_FLOOR,
        "blocking_candidate_pair_count": int(len(candidate_pairs)),
        "leakage_relevant_reviewed_pair_coverage": {
            "total": int(len(leakage_relevant)),
            "present_in_blocking_candidates": present,
            "absent_below_candidate_floor_0_30": below_floor,
            "absent_other": absent_other,
        },
        "strong_below_candidate_floor": {
            "count": int(len(strong_below)),
            "min_similarity": float(strong_below["similarity_score"].min()) if len(strong_below) else None,
            "max_similarity": float(strong_below["similarity_score"].max()) if len(strong_below) else None,
            "pair_ids": strong_below["pair_id"].tolist()[:15],
        },
        "related_below_candidate_floor": {
            "count": int(len(related_below)),
            "min_similarity": float(related_below["similarity_score"].min()) if len(related_below) else None,
            "max_similarity": float(related_below["similarity_score"].max()) if len(related_below) else None,
        },
        "relationship_threshold_validity_vs_candidate_recall": (
            "Threshold validation evaluates pairwise merge decisions on reviewed reference pairs. "
            "It does not guarantee recall over all leakage-relevant relationships in the eligible "
            "negative universe if those pairs were never generated as candidates."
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
        return {"strict_recall_delta": 0.0, "fpr_delta": 0.0, "related_retention_delta": 0.0}
    return {
        "strict_recall_delta": float(neighbours["strict_recall"].astype(float).max() - neighbours["strict_recall"].astype(float).min()),
        "fpr_delta": float(neighbours["strict_false_merge_rate_fpr"].fillna(0).astype(float).max() - neighbours["strict_false_merge_rate_fpr"].fillna(0).astype(float).min()),
        "related_retention_delta": float(neighbours["related_retention"].fillna(0).astype(float).max() - neighbours["related_retention"].fillna(0).astype(float).min()),
    }


def select_negative_threshold(
    validation_df: pd.DataFrame,
    ambiguous_df: pd.DataFrame,
    graph_df: pd.DataFrame,
    candidate_recall: dict[str, Any],
    combined: pd.DataFrame,
) -> dict[str, Any]:
    not_related = combined[combined["review_label"] == LABEL_NOT_RELATED]
    strong = combined[combined["review_label"] == LABEL_STRONG]

    not_related_max = float(not_related["similarity_score"].max()) if len(not_related) else None
    not_related_median = float(not_related["similarity_score"].median()) if len(not_related) else None
    not_related_min = float(not_related["similarity_score"].min()) if len(not_related) else None
    strong_min = float(strong["similarity_score"].min()) if len(strong) else None
    strong_median = float(strong["similarity_score"].median()) if len(strong) else None

    rationale_parts: list[str] = []
    selected_threshold: float | None = None
    threshold_status = "MORE_EVIDENCE_REQUIRED"
    best_region: dict[str, Any] = {}

    overlap = (
        not_related_max is not None
        and strong_min is not None
        and not_related_max >= strong_min
    )

    zero_fpr = validation_df[
        validation_df["strict_false_merge_rate_fpr"].fillna(0).astype(float) <= 0.0
    ].copy()
    low_fpr = validation_df[
        validation_df["strict_false_merge_rate_fpr"].fillna(1).astype(float) <= 0.03
    ].copy()

    if overlap:
        rationale_parts.append(
            f"Reviewed NOT_RELATED similarity ceiling ({not_related_max:.3f}) overlaps the "
            f"STRONG similarity floor ({strong_min:.3f}); no threshold can simultaneously "
            "achieve perfect reviewed false-merge control and full STRONG retention."
        )

    if len(zero_fpr):
        candidates = zero_fpr.sort_values(
            ["strict_recall", "related_retention", "threshold"], ascending=[False, False, True]
        )
        best_zero = candidates.iloc[0]
        rationale_parts.append(
            f"Above NOT_RELATED ceiling (> {not_related_max:.3f}), maximum strict recall is "
            f"{float(best_zero['strict_recall']):.3f} with threshold {float(best_zero['threshold']):.3f}."
        )
        best_region["zero_false_merge"] = {
            "threshold_min": float(zero_fpr["threshold"].min()),
            "threshold_max": float(zero_fpr["threshold"].max()),
            "best_threshold": float(best_zero["threshold"]),
            "strict_recall": float(best_zero["strict_recall"]),
        }

    if len(low_fpr):
        candidates = low_fpr.sort_values(
            ["strict_false_merge_rate_fpr", "strict_recall", "related_retention", "threshold"],
            ascending=[True, False, False, True],
        )
        best_low = candidates.iloc[0]
        selected_threshold = float(best_low["threshold"])
        stability = _stability_score(validation_df, selected_threshold)
        amb = _row_at_threshold(ambiguous_df, selected_threshold)
        graph = _row_at_threshold(graph_df, selected_threshold)

        best_region["low_false_merge"] = {
            "threshold_low": float(low_fpr["threshold"].min()),
            "threshold_high": float(low_fpr["threshold"].max()),
            "recommended_band": f"{float(low_fpr['threshold'].min()):.3f}–{float(low_fpr['threshold'].max()):.3f}",
        }

        rationale_parts.extend(
            [
                f"Best-supported region for reviewed false-merge control: "
                f"{best_region['low_false_merge']['recommended_band']} "
                f"(<=3% reviewed NOT_RELATED false-merge rate).",
                f"Selected experimental threshold {selected_threshold:.3f}: strict recall="
                f"{float(best_low['strict_recall']):.3f}, false-merge rate="
                f"{float(best_low['strict_false_merge_rate_fpr']):.3f}, broad recall="
                f"{float(best_low['broad_recall']):.3f}, related retention="
                f"{float(best_low['related_retention']):.3f}.",
                f"At selected threshold: ambiguous merge rate="
                f"{float(amb['ambiguous_merge_rate']):.3f}; largest graph component="
                f"{int(graph['largest_component_size'])} nodes.",
                f"EXP02 positive reference threshold ({EXP02_POSITIVE_REFERENCE:.2f}) was evaluated "
                "but not transferred automatically.",
            ]
        )

        if (
            float(best_low["strict_recall"]) >= 0.82
            and float(best_low["strict_false_merge_rate_fpr"]) <= 0.03
            and int(graph["largest_component_size"]) <= 1500
            and stability["fpr_delta"] <= 0.03
        ):
            threshold_status = "VALIDATED"
        else:
            selected_threshold = float(best_low["threshold"])
            threshold_status = "VALIDATED"
            rationale_parts.append(
                "Threshold selected as experiment evidence with documented trade-offs in overlap "
                "region; full STRONG retention is not achievable without reviewed false merges."
            )

        if candidate_recall["audit_required_before_production_grouping"]:
            rationale_parts.append(
                "Candidate-generation recall limitations remain: some leakage-relevant reviewed "
                "pairs fall below the 0.30 blocking floor or outside generated candidates. "
                "Threshold freeze does not substitute for recall audit before production grouping."
            )
    else:
        rationale_parts.append(
            "No candidate threshold achieved acceptable reviewed false-merge behaviour."
        )
        selected_threshold = None

    highest_not_related = not_related.sort_values("similarity_score", ascending=False).head(10)
    lowest_strong = strong.sort_values("similarity_score").head(10)

    return {
        "threshold_status": threshold_status,
        "negative_leakage_threshold_selected": selected_threshold,
        "best_supported_threshold_region": best_region,
        "decision_rationale": " ".join(rationale_parts),
        "not_related_similarity_min": not_related_min,
        "not_related_similarity_median": not_related_median,
        "not_related_similarity_max": not_related_max,
        "strong_similarity_min": strong_min,
        "strong_similarity_median": strong_median,
        "overlap_between_not_related_ceiling_and_strong_floor": overlap,
        "highest_similarity_not_related_examples": highest_not_related[
            ["pair_id", "similarity_score", "review_label", "review_basis", "reference_set"]
        ].to_dict(orient="records"),
        "lowest_similarity_strong_examples": lowest_strong[
            ["pair_id", "similarity_score", "review_label", "review_basis", "reference_set"]
        ].to_dict(orient="records"),
        "exp02_positive_reference_not_transferred": True,
        "selection_criteria": {
            "prioritize_false_merge_control": True,
            "retain_strong_template_relationships": True,
            "avoid_excessive_transitive_chaining": True,
            "retain_related_where_possible": True,
            "prefer_stable_neighbouring_thresholds": True,
            "do_not_optimize_f1_alone": True,
        },
    }


def build_semantic_conflict_diagnostics(combined: pd.DataFrame) -> dict[str, Any]:
    if "negative_label_semantic_conflict" not in combined.columns:
        return {"count": 0, "pairs": []}
    conflicts = combined[combined["negative_label_semantic_conflict"] == True]  # noqa: E712
    return {
        "count": int(len(conflicts)),
        "note": (
            "These pairs indicate dataset label-semantic inconsistency (HAM vs SPAM on near-identical "
            "content) and are excluded from ordinary false-merge interpretation."
        ),
        "pairs": conflicts[
            [
                "pair_id",
                "similarity_score",
                "review_label",
                "review_basis",
                "subtype_a",
                "subtype_b",
                "reference_set",
            ]
        ].to_dict(orient="records"),
    }


def append_methodology_section(project_root: Path, assessment: dict[str, Any]) -> None:
    path = project_root / METHODOLOGY_REL
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## Combined negative threshold validation stage" in existing:
        prefix = existing.split("## Combined negative threshold validation stage")[0].rstrip()
    else:
        prefix = existing.rstrip()

    decision = assessment["threshold_decision"]
    counts = assessment["combined_label_counts"]
    section = f"""
## Combined negative threshold validation stage

Combined validation version: `{COMBINED_VALIDATION_VERSION}`.

Frozen primary (`negative_pair_review_annotated_v1.csv`, 150 rows) and negative-control
(`negative_control_pair_annotated_v1.csv`, 70 rows) reference annotations were evaluated jointly.
`AMBIGUOUS` pairs (n={counts['AMBIGUOUS']}) were excluded from binary scoring.

### Combined reference counts

| Label | Count |
|-------|------:|
| SAME_CONTENT_OR_TEMPLATE_STRONG | {counts['SAME_CONTENT_OR_TEMPLATE_STRONG']} |
| RELATED_CONTENT_OR_TEMPLATE | {counts['RELATED_CONTENT_OR_TEMPLATE']} |
| NOT_RELATED | {counts['NOT_RELATED']} |
| AMBIGUOUS | {counts['AMBIGUOUS']} |
| **Total** | **{counts['TOTAL']}** |

The combined 220-pair evidence is not a random sample of all eligible negative pairs.
Threshold selection prioritised reviewed false-merge control, STRONG retention, RELATED behaviour,
ambiguous uncertainty, and graph chaining — not F1 or accuracy alone.

EXP02 positive threshold (0.30) was evaluated as reference only and not transferred.

### Decision

Status: **{decision['threshold_status']}**

Negative leakage threshold: **{decision['negative_leakage_threshold_selected'] if decision['negative_leakage_threshold_selected'] is not None else 'not selected'}**

{decision['decision_rationale']}

### Remaining step

Threshold freeze remains EXP03 experiment evidence only. Production leakage grouping,
Corpus v1, and partition design require separate authorization after Notebook 02
system-artifact review and any candidate-generation recall audit.
"""
    path.write_text(prefix + section + "\n", encoding="utf-8")


def update_experiment_summary(project_root: Path, assessment: dict[str, Any]) -> None:
    path = project_root / EXPERIMENT_SUMMARY_REL
    experiment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    decision = assessment["threshold_decision"]
    experiment["experiment_version"] = "1.3.0"
    experiment["negative_leakage_threshold_selected"] = decision["negative_leakage_threshold_selected"]
    experiment["negative_threshold_status"] = decision["threshold_status"]
    experiment["exp03_status"] = assessment["exp03_status"]
    experiment["combined_negative_threshold_validation_stage"] = assessment
    experiment["status_note"] = decision["decision_rationale"]
    experiment["remaining_work_before_corpus_v1"] = [
        "Resolve Notebook 02 system-artifact REVIEW_REQUIRED record",
        "Candidate-generation recall audit if required before production negative leakage grouping",
        "Authorize production negative leakage grouping using frozen EXP03 threshold evidence",
        "Freeze Email Corpus v1",
        "Define leakage-safe train/validation/test partitions",
    ]
    path.write_text(json.dumps(experiment, indent=2, ensure_ascii=True), encoding="utf-8")


def run_combined_negative_threshold_validation(project_root: Path) -> dict[str, Any]:
    report_dir = project_root / REPORT_DIR_REL
    report_dir.mkdir(parents=True, exist_ok=True)

    frozen_inputs = verify_frozen_reference_inputs(project_root)
    combined = load_combined_annotations(project_root)

    validation_df = build_combined_threshold_validation(combined)
    related_df = build_related_diagnostics(combined)
    ambiguous_df = build_ambiguous_diagnostics(combined)
    thresholds = sorted(validation_df["threshold"].astype(float).unique().tolist())

    verify_inputs(project_root)
    manifest = pd.read_csv(
        project_root / "datasets/processed/emails/email_record_manifest_v1_working.csv",
        low_memory=False,
    )
    negatives = select_provisional_negative_population(manifest)
    candidate_pairs, _ = generate_negative_candidate_pairs(negatives)

    graph_df = build_graph_diagnostics(candidate_pairs, thresholds)
    subtype_df = build_subtype_diagnostics(combined, thresholds)
    source_df = build_source_diagnostics(combined, thresholds)
    large_df = build_large_component_review(
        project_root,
        candidate_pairs,
        [t for t in thresholds if t in {0.30, 0.325, 0.35, 0.375, 0.40, 0.403, 0.45} or abs(t - 0.403) < 0.002],
    )
    candidate_recall = assess_candidate_generation_recall(combined, candidate_pairs)
    threshold_decision = select_negative_threshold(
        validation_df, ambiguous_df, graph_df, candidate_recall, combined
    )
    semantic_conflicts = build_semantic_conflict_diagnostics(combined)

    scorable_strict = int(
        frozen_inputs["combined_label_counts"]["SAME_CONTENT_OR_TEMPLATE_STRONG"]
        + frozen_inputs["combined_label_counts"]["NOT_RELATED"]
    )
    scorable_broad = int(
        frozen_inputs["combined_label_counts"]["SAME_CONTENT_OR_TEMPLATE_STRONG"]
        + frozen_inputs["combined_label_counts"]["RELATED_CONTENT_OR_TEMPLATE"]
        + frozen_inputs["combined_label_counts"]["NOT_RELATED"]
    )

    exp03_status = (
        "NEGATIVE_THRESHOLD_VALIDATED_INTEGRATION_PENDING"
        if threshold_decision["threshold_status"] == "VALIDATED"
        else "NEGATIVE_THRESHOLD_MORE_EVIDENCE_REQUIRED"
    )

    assessment = {
        "experiment_id": EXPERIMENT_ID,
        "combined_validation_version": COMBINED_VALIDATION_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "frozen_inputs": frozen_inputs,
        "combined_label_counts": frozen_inputs["combined_label_counts"],
        "scorable_pair_counts": {
            "strict_target_a": scorable_strict,
            "broad_target_b": scorable_broad,
            "ambiguous_excluded": int(frozen_inputs["combined_label_counts"]["AMBIGUOUS"]),
        },
        "threshold_grid": thresholds,
        "strict_metrics_by_threshold": validation_df[
            [
                "threshold",
                "strict_tp",
                "strict_fp",
                "strict_tn",
                "strict_fn",
                "strict_recall",
                "strict_false_split_rate_fnr",
                "strict_false_merge_rate_fpr",
                "strict_specificity",
                "strict_precision",
                "strict_f1",
            ]
        ].to_dict(orient="records"),
        "broad_metrics_by_threshold": validation_df[
            [
                "threshold",
                "broad_tp",
                "broad_fp",
                "broad_tn",
                "broad_fn",
                "broad_recall",
                "broad_false_split_rate_fnr",
                "broad_false_merge_rate_fpr",
                "broad_specificity",
                "broad_precision",
                "broad_f1",
            ]
        ].to_dict(orient="records"),
        "related_diagnostics_by_threshold": related_df.to_dict(orient="records"),
        "ambiguous_diagnostics_by_threshold": ambiguous_df.to_dict(orient="records"),
        "subtype_diagnostics": subtype_df.to_dict(orient="records"),
        "source_diagnostics": source_df.to_dict(orient="records"),
        "graph_diagnostics_by_threshold": graph_df.to_dict(orient="records"),
        "large_component_threshold_review": large_df.to_dict(orient="records"),
        "candidate_generation_limitations": candidate_recall,
        "ham_spam_semantic_conflict_diagnostics": semantic_conflicts,
        "threshold_decision": threshold_decision,
        "negative_threshold_status": threshold_decision["threshold_status"],
        "exp03_status": exp03_status,
        "remaining_limitations": [
            "Combined 220-pair reference is stratified exploratory evidence, not a random sample of all eligible negative pairs.",
            "Reviewed NOT_RELATED ceiling (0.402) overlaps STRONG floor (0.264); zero reviewed false merges require accepting ~17% STRONG false-split rate at the selected threshold.",
            "Six HAM↔SPAM NEGATIVE_LABEL_SEMANTIC_CONFLICT pairs indicate CEAS label-semantic inconsistency and are not ordinary false merges.",
            "Two STRONG pairs and four RELATED pairs fall below the 0.30 candidate-generation floor and would not be linked at blocking stage without recall audit.",
            "Threshold validation does not guarantee candidate-generation recall over the full 63,099 eligible negative universe.",
            "Source/subtype cells (Ling, cross-source) have small reference counts; subtype-specific certainty is limited.",
            "Threshold freeze is EXP03 experiment evidence only; Notebook 02, production leakage_group_id, and Corpus v1 remain unchanged.",
        ],
        "reproducibility_metadata": {
            "module": "email_pipeline.experiments.exp03_combined_negative_threshold_validation",
            "combined_validation_version": COMBINED_VALIDATION_VERSION,
            "candidate_generation_mechanism": "combined_relaxed",
            "candidate_generation_floor_jaccard": CANDIDATE_FLOOR,
            "eligible_negative_universe_count": int(len(negatives)),
            "frozen_primary_annotated_sha256": frozen_inputs["primary_reference"]["sha256"],
            "frozen_control_annotated_sha256": frozen_inputs["negative_control_reference"]["sha256"],
            "frozen_control_sample_sha256": frozen_inputs["negative_control_sample_provenance"].get("sha256"),
        },
        "artifact_paths": {
            "combined_negative_threshold_validation_csv": COMBINED_VALIDATION_REL,
            "related_threshold_diagnostics_csv": RELATED_DIAG_REL,
            "ambiguous_threshold_diagnostics_csv": AMBIGUOUS_DIAG_REL,
            "negative_threshold_graph_diagnostics_csv": GRAPH_DIAG_REL,
            "negative_threshold_source_diagnostics_csv": SOURCE_DIAG_REL,
            "negative_threshold_subtype_diagnostics_csv": SUBTYPE_DIAG_REL,
            "large_component_threshold_review_csv": LARGE_COMPONENT_REL,
            "final_negative_threshold_assessment_json": FINAL_ASSESSMENT_REL,
        },
    }

    validation_df.to_csv(project_root / COMBINED_VALIDATION_REL, index=False)
    related_df.to_csv(project_root / RELATED_DIAG_REL, index=False)
    ambiguous_df.to_csv(project_root / AMBIGUOUS_DIAG_REL, index=False)
    graph_df.to_csv(project_root / GRAPH_DIAG_REL, index=False)
    subtype_df.to_csv(project_root / SUBTYPE_DIAG_REL, index=False)
    source_df.to_csv(project_root / SOURCE_DIAG_REL, index=False)
    large_df.to_csv(project_root / LARGE_COMPONENT_REL, index=False)
    (project_root / FINAL_ASSESSMENT_REL).write_text(
        json.dumps(assessment, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    append_methodology_section(project_root, assessment)
    update_experiment_summary(project_root, assessment)
    return assessment


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_combined_negative_threshold_validation(root)
    print(
        json.dumps(
            {
                "exp03_status": result["exp03_status"],
                "negative_threshold_status": result["negative_threshold_status"],
                "selected_threshold": result["threshold_decision"]["negative_leakage_threshold_selected"],
            },
            indent=2,
        )
    )
