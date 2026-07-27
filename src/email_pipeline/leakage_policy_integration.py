"""Integrate validated EXP02/EXP03 leakage policies into Notebook 02 preprocessing."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from email_pipeline.experiments.exp02_campaign_grouping import (
    select_provisional_positive_population,
)
from email_pipeline.experiments.exp03_negative_leakage import (
    COMBINED_RELAXED_PARAMS,
    generate_negative_candidate_pairs,
    negative_subtype,
    select_provisional_negative_population,
)
from email_pipeline.experiments.exp02_combined_threshold_validation import enhanced_component_stats
from email_pipeline.preprocessing import (
    build_near_dup_shingle_map,
    candidate_pairs_from_index,
    pairs_to_dataframe,
    sha256_file,
)

LEAKAGE_POLICY_VERSION = "leakage_policy_integration_v1"

EXP02_FINAL_ASSESSMENT_REL = (
    "reports/email_preprocessing/experiments/exp02_campaign_grouping/final_threshold_assessment.json"
)
EXP02_RECALL_SUMMARY_REL = (
    "reports/email_preprocessing/experiments/exp02_campaign_grouping/candidate_generation_recall_summary.json"
)
EXP03_FINAL_ASSESSMENT_REL = (
    "reports/email_preprocessing/experiments/exp03_negative_leakage/final_negative_threshold_assessment.json"
)
EXP03_RECALL_SUMMARY_REL = (
    "reports/email_preprocessing/experiments/exp03_negative_leakage/negative_candidate_recall_summary.json"
)
EXP02_SYSTEM_ARTIFACT_REVIEW_REL = (
    "reports/email_preprocessing/experiments/exp02_campaign_grouping/system_artifact_review.md"
)

PRE_INTEGRATION_MANIFEST_SHA256 = (
    "dbe88fbca66c21dcfdde7c7b2140223278d9fe5da15ca43a6571b51eedc2403a"
)
PRE_INTEGRATION_MANIFEST_ROWS = 87786

POSITIVE_LEAKAGE_THRESHOLD = 0.30
NEGATIVE_LEAKAGE_THRESHOLD = 0.403439

POSITIVE_CANDIDATE_MECHANISM = "combined_relaxed"
NEGATIVE_CANDIDATE_MECHANISM = "combined_relaxed"

POSITIVE_CANDIDATE_PARAMS = {
    "min_shared_shingles": 2,
    "max_rare_df": 16,
    "max_posting_list": 24,
}
NEGATIVE_CANDIDATE_PARAMS = dict(COMBINED_RELAXED_PARAMS)

CANDIDATE_FLOOR_JACCARD = 0.30

FROZEN_EVIDENCE_PATHS = [
    EXP02_FINAL_ASSESSMENT_REL,
    EXP02_RECALL_SUMMARY_REL,
    "reports/email_preprocessing/experiments/exp02_campaign_grouping/pair_review_annotated_v1.csv",
    EXP03_FINAL_ASSESSMENT_REL,
    EXP03_RECALL_SUMMARY_REL,
    "reports/email_preprocessing/experiments/exp03_negative_leakage/negative_pair_review_annotated_v1.csv",
    EXP02_SYSTEM_ARTIFACT_REVIEW_REL,
]

NAZARIO_SYSTEM_ARTIFACT_RECORD = "nazario:000069"


class LeakageIntegrationError(Exception):
    """Raised when frozen evidence or integration invariants fail."""


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise LeakageIntegrationError(f"Required frozen evidence missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_frozen_experiment_evidence(project_root: Path) -> dict[str, Any]:
    """Load and verify EXP02/EXP03 persisted policy artifacts."""
    exp02_assessment = _load_json(project_root / EXP02_FINAL_ASSESSMENT_REL)
    exp02_recall = _load_json(project_root / EXP02_RECALL_SUMMARY_REL)
    exp03_assessment = _load_json(project_root / EXP03_FINAL_ASSESSMENT_REL)
    exp03_recall = _load_json(project_root / EXP03_RECALL_SUMMARY_REL)

    exp02_threshold = float(exp02_assessment["threshold_decision"]["final_threshold"])
    if abs(exp02_threshold - POSITIVE_LEAKAGE_THRESHOLD) > 1e-9:
        raise LeakageIntegrationError(
            f"EXP02 threshold mismatch: artifact={exp02_threshold}, "
            f"integration={POSITIVE_LEAKAGE_THRESHOLD}"
        )

    exp02_recall_status = exp02_recall.get("exp02_status") or exp02_recall.get("decision", {}).get(
        "decision_status"
    )
    if exp02_recall_status != "CANDIDATE_GENERATION_EXTENSION_SUPPORTED":
        raise LeakageIntegrationError(
            f"EXP02 recall status not integration-ready: {exp02_recall_status}"
        )

    recommended_positive = exp02_recall.get("decision", {}).get("recommended_candidate_mechanism")
    if recommended_positive != POSITIVE_CANDIDATE_MECHANISM:
        raise LeakageIntegrationError(
            f"EXP02 candidate mechanism mismatch: {recommended_positive}"
        )

    exp03_threshold = float(
        exp03_assessment["threshold_decision"]["negative_leakage_threshold_selected"]
    )
    if abs(exp03_threshold - NEGATIVE_LEAKAGE_THRESHOLD) > 1e-9:
        raise LeakageIntegrationError(
            f"EXP03 threshold mismatch: artifact={exp03_threshold}, "
            f"integration={NEGATIVE_LEAKAGE_THRESHOLD}"
        )

    exp03_recall_status = exp03_recall.get("decision", {}).get("negative_candidate_generation_status")
    if exp03_recall_status != "CURRENT_MECHANISM_SUPPORTED":
        raise LeakageIntegrationError(
            f"EXP03 recall status not integration-ready: {exp03_recall_status}"
        )

    te_recall = exp03_recall.get("threshold_eligible_reference_recall", {}).get(
        "combined_leakage_relevant", {}
    )
    if te_recall.get("threshold_eligible_reference_recall") != 1.0:
        raise LeakageIntegrationError("EXP03 threshold-eligible combined recall is not 1.0")

    artifact_review = project_root / EXP02_SYSTEM_ARTIFACT_REVIEW_REL
    if not artifact_review.exists():
        raise LeakageIntegrationError("EXP02 system_artifact_review.md is missing")
    review_text = artifact_review.read_text(encoding="utf-8")
    if "EXCLUDE_SYSTEM_ARTIFACT" not in review_text or NAZARIO_SYSTEM_ARTIFACT_RECORD not in review_text:
        raise LeakageIntegrationError(
            "EXP02 system artifact review does not document nazario:000069 exclusion"
        )

    evidence_hashes = {
        rel: sha256_file(project_root / rel)
        for rel in FROZEN_EVIDENCE_PATHS
        if (project_root / rel).exists()
    }

    return {
        "exp02_threshold": exp02_threshold,
        "exp02_recall_status": exp02_recall_status,
        "exp02_candidate_mechanism": recommended_positive,
        "exp03_threshold": exp03_threshold,
        "exp03_recall_status": exp03_recall_status,
        "exp03_candidate_mechanism": exp03_recall.get("current_mechanism", {}).get("name"),
        "frozen_evidence_sha256": evidence_hashes,
    }


def verify_pre_integration_manifest(project_root: Path) -> dict[str, Any]:
    manifest_path = project_root / "datasets/processed/emails/email_record_manifest_v1_working.csv"
    if not manifest_path.exists():
        raise LeakageIntegrationError("Working manifest missing before integration")

    file_sha = sha256_file(manifest_path)
    manifest = pd.read_csv(manifest_path, low_memory=False)
    row_count = int(len(manifest))
    unique_ids = int(manifest["source_record_id"].nunique())

    prior_integrated = (
        "leakage_policy_version" in manifest.columns
        and manifest["leakage_policy_version"].fillna("").astype(str).str.strip().ne("").any()
    )

    result = {
        "path": str(manifest_path.relative_to(project_root)).replace("\\", "/"),
        "sha256": file_sha,
        "row_count": row_count,
        "unique_source_record_id": unique_ids,
        "documented_prior_sha256": PRE_INTEGRATION_MANIFEST_SHA256,
        "sha256_matches_documented_prior": file_sha == PRE_INTEGRATION_MANIFEST_SHA256,
        "prior_leakage_integration_detected": prior_integrated,
    }

    if row_count != PRE_INTEGRATION_MANIFEST_ROWS:
        result["row_count_discrepancy"] = (
            f"Expected {PRE_INTEGRATION_MANIFEST_ROWS}, found {row_count}"
        )
        raise LeakageIntegrationError(result["row_count_discrepancy"])
    if unique_ids != row_count:
        raise LeakageIntegrationError("Pre-integration manifest source_record_id is not unique")
    if not prior_integrated and file_sha != PRE_INTEGRATION_MANIFEST_SHA256:
        raise LeakageIntegrationError(
            "Pre-integration manifest SHA-256 does not match documented prior state; "
            f"expected {PRE_INTEGRATION_MANIFEST_SHA256}, got {file_sha}"
        )

    return result


def generate_positive_candidate_pairs_relaxed(positives: pd.DataFrame) -> pd.DataFrame:
    """EXP02 validated combined_relaxed candidate generation for positives."""
    shingle_map, source_map = build_near_dup_shingle_map(positives)
    params = POSITIVE_CANDIDATE_PARAMS

    within_pairs: list[tuple[int, int, float]] = []
    for _, subset in positives.groupby("source_dataset"):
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
        positives.index.tolist(),
        shingle_map,
        require_cross_source=True,
        source_map=source_map,
        max_pairs=500_000,
        **params,
    )

    within_df = pairs_to_dataframe(
        positives,
        within_pairs,
        scope="positive_within_source",
        review_status="LEAKAGE_CANDIDATE",
    )
    cross_df = pairs_to_dataframe(
        positives,
        cross_pairs,
        scope="positive_cross_source",
        review_status="LEAKAGE_CANDIDATE",
    )
    if within_df.empty and cross_df.empty:
        return pd.DataFrame()
    if within_df.empty:
        combined = cross_df
    elif cross_df.empty:
        combined = within_df
    else:
        combined = pd.concat([within_df, cross_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["email_id_a", "email_id_b"], keep="first")
    return combined.sort_values("jaccard_similarity", ascending=False).reset_index(drop=True)


def _union_find_components(all_nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, list[str]]:
    parent: dict[str, str] = {n: n for n in all_nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in edges:
        if a in parent and b in parent:
            union(a, b)

    components: dict[str, list[str]] = defaultdict(list)
    for node in all_nodes:
        components[find(node)].append(node)

    return {root: sorted(members) for root, members in components.items()}


def stable_leakage_group_id(prefix: str, member_source_record_ids: list[str]) -> str:
    canonical = "|".join(sorted(member_source_record_ids))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def build_leakage_groups(
    universe: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    *,
    relationship_threshold: float,
    id_prefix: str,
    id_field: str = "source_record_id",
) -> tuple[dict[str, str], dict[str, int], list[dict[str, Any]], pd.DataFrame]:
    """Construct connected leakage groups from threshold-filtered candidate edges."""
    all_ids = sorted(universe[id_field].astype(str).tolist())

    edge_rows: list[dict[str, Any]] = []
    graph_edges: list[tuple[str, str]] = []
    for _, row in candidate_pairs.iterrows():
        sim = float(row["jaccard_similarity"])
        if sim < relationship_threshold:
            continue
        a = str(row["email_id_a"])
        b = str(row["email_id_b"])
        graph_edges.append((a, b))
        edge_rows.append(
            {
                "email_id_a": a,
                "email_id_b": b,
                "source_record_id_a": a,
                "source_record_id_b": b,
                "jaccard_similarity": sim,
            }
        )

    components = _union_find_components(all_ids, graph_edges)
    assignment: dict[str, str] = {}
    sizes: dict[str, int] = {}
    group_rows: list[dict[str, Any]] = []

    lookup = universe.set_index(id_field, drop=False)
    edge_df = pd.DataFrame(edge_rows)

    for members in components.values():
        gid = stable_leakage_group_id(id_prefix, members)
        size = len(members)
        for mid in members:
            assignment[mid] = gid
            sizes[mid] = size

        member_edges = edge_df[
            edge_df["email_id_a"].isin(members) & edge_df["email_id_b"].isin(members)
        ]
        sims = member_edges["jaccard_similarity"].astype(float) if len(member_edges) else pd.Series(dtype=float)

        source_counts = Counter(str(lookup.loc[m, "source_dataset"]) for m in members if m in lookup.index)
        group_rows.append(
            {
                "leakage_group_id": gid,
                "group_size": size,
                "member_source_record_ids": "|".join(members),
                "edge_count": int(len(member_edges)),
                "edge_similarity_min": float(sims.min()) if len(sims) else None,
                "edge_similarity_mean": round(float(sims.mean()), 6) if len(sims) else None,
                "edge_similarity_max": float(sims.max()) if len(sims) else None,
                "weakest_edge_similarity": float(sims.min()) if len(sims) else None,
                "source_distribution": json.dumps(dict(source_counts), sort_keys=True),
            }
        )

    groups_df = pd.DataFrame(group_rows).sort_values(
        ["group_size", "leakage_group_id"], ascending=[False, True]
    )
    return assignment, sizes, group_rows, groups_df


def positive_pool_label(row: pd.Series) -> str:
    if (
        row["source_dataset"] == "nazario"
        and row["semantic_class"] == "phishing"
        and row["language"] == "en"
        and row["eligibility_status"] == "ELIGIBLE"
        and row["is_canonical"]
    ):
        return "REAL_PHISHING_POOL"
    if (
        row["source_dataset"] == "phishfuzzer_original_seed_v1"
        and row["audit_category"] == "CLEAR_PHISHING"
        and row["language"] == "en"
        and row["eligibility_status"] == "ELIGIBLE"
        and row["is_canonical"]
    ):
        return "SUPPLEMENTARY_PHISHING_POOL"
    return ""


def group_size_diagnostics(
    universe: pd.DataFrame,
    assignment: dict[str, str],
    *,
    leakage_class: str,
) -> dict[str, Any]:
    group_sizes = Counter(assignment.values())
    sizes = sorted(group_sizes.values(), reverse=True)
    singleton_groups = sum(1 for s in group_sizes.values() if s == 1)
    non_singleton_groups = sum(1 for s in group_sizes.values() if s > 1)
    records_in_non_singleton = sum(s for s in group_sizes.values() if s > 1)

    def count_gt(threshold: int) -> int:
        return sum(1 for s in group_sizes.values() if s > threshold)

    return {
        "leakage_group_class": leakage_class,
        "total_eligible_records": int(len(universe)),
        "total_leakage_groups": int(len(group_sizes)),
        "singleton_groups": int(singleton_groups),
        "non_singleton_groups": int(non_singleton_groups),
        "records_in_non_singleton_groups": int(records_in_non_singleton),
        "largest_group": int(max(sizes)) if sizes else 0,
        "median_group_size": float(np.median(sizes)) if sizes else 0.0,
        "groups_gt_2": count_gt(2),
        "groups_gt_5": count_gt(5),
        "groups_gt_10": count_gt(10),
        "groups_gt_25": count_gt(25),
        "groups_gt_50": count_gt(50),
        "groups_gt_100": count_gt(100),
    }


def build_chaining_diagnostics(
    groups_df: pd.DataFrame,
    universe: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    *,
    relationship_threshold: float,
    leakage_class: str,
    min_size: int = 10,
) -> pd.DataFrame:
    """Transitive-chaining diagnostics for large non-singleton leakage groups."""
    lookup = universe.set_index("source_record_id", drop=False)
    rows: list[dict[str, Any]] = []

    large = groups_df[groups_df["group_size"] >= min_size].copy()
    for _, group in large.iterrows():
        members = group["member_source_record_ids"].split("|")
        member_set = set(members)
        edges = candidate_pairs[
            candidate_pairs["email_id_a"].isin(member_set)
            & candidate_pairs["email_id_b"].isin(member_set)
            & (candidate_pairs["jaccard_similarity"].astype(float) >= relationship_threshold)
        ]
        sims = edges["jaccard_similarity"].astype(float)
        n_nodes = len(members)
        n_edges = len(edges)
        max_edges = n_nodes * (n_nodes - 1) / 2
        density = round(n_edges / max_edges, 6) if max_edges else 0.0

        source_comp = Counter(str(lookup.loc[m, "source_dataset"]) for m in members if m in lookup.index)
        if leakage_class == "POSITIVE":
            pool_comp = Counter(
                positive_pool_label(lookup.loc[m]) or "OTHER" for m in members if m in lookup.index
            )
            composition = {"pool": dict(pool_comp), "source": dict(source_comp)}
        else:
            subtype_comp = Counter(
                negative_subtype(lookup.loc[m, "semantic_class"]) for m in members if m in lookup.index
            )
            composition = {"subtype": dict(subtype_comp), "source": dict(source_comp)}

        weakest = float(sims.min()) if len(sims) else None
        suspicious = (
            group["group_size"] >= 25
            and weakest is not None
            and weakest < relationship_threshold + 0.05
            and len(source_comp) > 1
        )

        rows.append(
            {
                "leakage_group_id": group["leakage_group_id"],
                "leakage_group_class": leakage_class,
                "node_count": n_nodes,
                "edge_count": n_edges,
                "edge_similarity_min": weakest,
                "edge_similarity_median": float(sims.median()) if len(sims) else None,
                "edge_similarity_max": float(sims.max()) if len(sims) else None,
                "graph_density": density,
                "weakest_included_edge": weakest,
                "composition_json": json.dumps(composition, sort_keys=True),
                "suspicious_weak_edge_chaining": suspicious,
            }
        )

    return pd.DataFrame(rows).sort_values(["node_count", "leakage_group_id"], ascending=[False, True])


def build_negative_semantic_conflicts_report(
    candidate_pairs: pd.DataFrame,
    relationship_threshold: float,
    project_root: Path,
) -> pd.DataFrame:
    """Document HAM/SPAM semantic conflicts from threshold-eligible negative pairs."""
    exp03_recall = _load_json(project_root / EXP03_RECALL_SUMMARY_REL)
    annotated_pairs = {
        p["pair_id"]: p
        for p in exp03_recall.get("ham_spam_semantic_conflict_findings", {}).get("pairs", [])
    }

    eligible = candidate_pairs[
        (candidate_pairs["jaccard_similarity"].astype(float) >= relationship_threshold)
        & (candidate_pairs["subtype_pair"] == "HAM_SPAM")
    ].copy()

    rows: list[dict[str, Any]] = []
    for _, row in eligible.iterrows():
        pair_id = str(row["pair_id"])
        annotated = annotated_pairs.get(pair_id)
        rows.append(
            {
                "pair_id": pair_id,
                "record_a_id": row["email_id_a"],
                "record_b_id": row["email_id_b"],
                "source_a": row["source_dataset_a"],
                "source_b": row["source_dataset_b"],
                "subtype_a": row["subtype_a"],
                "subtype_b": row["subtype_b"],
                "jaccard_similarity": float(row["jaccard_similarity"]),
                "relationship_threshold": relationship_threshold,
                "evidence_status": "EXP03_ANNOTATED_CONFLICT" if annotated else "THRESHOLD_ELIGIBLE_HAM_SPAM",
                "review_label": annotated.get("review_label", "") if annotated else "",
                "review_basis": annotated.get("review_basis", "") if annotated else "",
                "reference_set": annotated.get("reference_set", "") if annotated else "",
                "note": (
                    "Dataset label-semantic inconsistency (HAM vs SPAM on near-identical content). "
                    "Not relabelled; documented for partition-safety review."
                ),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "pair_id",
                "record_a_id",
                "record_b_id",
                "source_a",
                "source_b",
                "subtype_a",
                "subtype_b",
                "jaccard_similarity",
                "relationship_threshold",
                "evidence_status",
                "review_label",
                "review_basis",
                "reference_set",
                "note",
            ]
        )

    return pd.DataFrame(rows).sort_values("jaccard_similarity", ascending=False).reset_index(drop=True)


def apply_manifest_leakage_fields(
    records: pd.DataFrame,
    pos_assignment: dict[str, str],
    pos_sizes: dict[str, int],
    neg_assignment: dict[str, str],
    neg_sizes: dict[str, int],
) -> pd.DataFrame:
    records = records.copy()
    records["leakage_group_id"] = ""
    records["leakage_group_class"] = ""
    records["leakage_group_size"] = pd.NA
    records["leakage_policy_version"] = ""

    for idx, row in records.iterrows():
        sid = str(row["source_record_id"])
        if sid in pos_assignment:
            records.at[idx, "leakage_group_id"] = pos_assignment[sid]
            records.at[idx, "leakage_group_class"] = "POSITIVE"
            records.at[idx, "leakage_group_size"] = int(pos_sizes[sid])
            records.at[idx, "leakage_policy_version"] = LEAKAGE_POLICY_VERSION
        elif sid in neg_assignment:
            records.at[idx, "leakage_group_id"] = neg_assignment[sid]
            records.at[idx, "leakage_group_class"] = "NEGATIVE"
            records.at[idx, "leakage_group_size"] = int(neg_sizes[sid])
            records.at[idx, "leakage_policy_version"] = LEAKAGE_POLICY_VERSION

    records["leakage_group_size"] = records["leakage_group_size"].astype("Int64")
    return records


def assert_integration_invariants(
    records: pd.DataFrame,
    pos_universe: pd.DataFrame,
    neg_universe: pd.DataFrame,
    pos_assignment: dict[str, str],
    neg_assignment: dict[str, str],
    pre_manifest: dict[str, Any],
    frozen_hashes_before: dict[str, str],
    project_root: Path,
) -> dict[str, Any]:
    errors: list[str] = []

    if len(records) != PRE_INTEGRATION_MANIFEST_ROWS:
        errors.append(f"Row count changed: {len(records)} != {PRE_INTEGRATION_MANIFEST_ROWS}")
    if records["source_record_id"].nunique() != len(records):
        errors.append("source_record_id is not unique after integration")

    for _, row in pos_universe.iterrows():
        sid = str(row["source_record_id"])
        if sid not in pos_assignment or not pos_assignment[sid]:
            errors.append(f"Eligible positive missing leakage group: {sid}")

    for _, row in neg_universe.iterrows():
        sid = str(row["source_record_id"])
        if sid not in neg_assignment or not neg_assignment[sid]:
            errors.append(f"Eligible negative missing leakage group: {sid}")

    pos_group_ids = {pos_assignment[str(r["source_record_id"])] for _, r in pos_universe.iterrows()}
    neg_group_ids = {neg_assignment[str(r["source_record_id"])] for _, r in neg_universe.iterrows()}
    if pos_group_ids & neg_group_ids:
        errors.append("Positive and negative leakage groups share identifiers")

    nazario_row = records[records["source_record_id"] == NAZARIO_SYSTEM_ARTIFACT_RECORD]
    if len(nazario_row) != 1:
        errors.append("nazario:000069 not found exactly once")
    else:
        status = str(nazario_row.iloc[0]["eligibility_status"])
        reason = str(nazario_row.iloc[0]["primary_disposition_reason"])
        if status != "EXCLUDED" or reason != "SYSTEM_ARTIFACT":
            errors.append(
                f"nazario:000069 not excluded as SYSTEM_ARTIFACT: {status}/{reason}"
            )

    review_count = int((records["eligibility_status"] == "REVIEW_REQUIRED").sum())
    if review_count != 0:
        errors.append(f"REVIEW_REQUIRED count not zero after integration: {review_count}")

    frozen_hashes_after = {
        rel: sha256_file(project_root / rel)
        for rel in FROZEN_EVIDENCE_PATHS
        if (project_root / rel).exists()
    }
    for rel, before in frozen_hashes_before.items():
        if frozen_hashes_after.get(rel) != before:
            errors.append(f"Frozen EXP evidence changed: {rel}")

    if errors:
        raise LeakageIntegrationError("Integration invariant failures:\n" + "\n".join(errors))

    return {
        "invariants_passed": True,
        "raw_row_count": int(len(records)),
        "unique_source_record_id": int(records["source_record_id"].nunique()),
        "pre_integration_manifest_sha256": pre_manifest["sha256"],
        "review_required_count": review_count,
        "frozen_evidence_unchanged": True,
    }


def integrate_leakage_policies(
    records: pd.DataFrame,
    project_root: Path,
    *,
    write_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply validated EXP02/EXP03 leakage grouping to working manifest records."""
    start = time.perf_counter()
    pre_manifest = verify_pre_integration_manifest(project_root)
    frozen_evidence = verify_frozen_experiment_evidence(project_root)
    frozen_hashes_before = dict(frozen_evidence["frozen_evidence_sha256"])

    positives = select_provisional_positive_population(records)
    negatives = select_provisional_negative_population(records)

    pos_candidates = generate_positive_candidate_pairs_relaxed(positives)
    neg_candidates, neg_candidate_runtime = generate_negative_candidate_pairs(negatives)

    pos_assignment, pos_sizes, pos_group_rows, pos_groups_df = build_leakage_groups(
        positives,
        pos_candidates,
        relationship_threshold=POSITIVE_LEAKAGE_THRESHOLD,
        id_prefix="POS_LG",
    )
    neg_assignment, neg_sizes, neg_group_rows, neg_groups_df = build_leakage_groups(
        negatives,
        neg_candidates,
        relationship_threshold=NEGATIVE_LEAKAGE_THRESHOLD,
        id_prefix="NEG_LG",
    )

    records = apply_manifest_leakage_fields(records, pos_assignment, pos_sizes, neg_assignment, neg_sizes)

    pos_diag = group_size_diagnostics(positives, pos_assignment, leakage_class="POSITIVE")
    neg_diag = group_size_diagnostics(negatives, neg_assignment, leakage_class="NEGATIVE")

    pos_edges = [
        (str(r["email_id_a"]), str(r["email_id_b"]))
        for _, r in pos_candidates.iterrows()
        if float(r["jaccard_similarity"]) >= POSITIVE_LEAKAGE_THRESHOLD
    ]
    neg_edges = [
        (str(r["email_id_a"]), str(r["email_id_b"]))
        for _, r in neg_candidates.iterrows()
        if float(r["jaccard_similarity"]) >= NEGATIVE_LEAKAGE_THRESHOLD
    ]
    pos_graph_stats = enhanced_component_stats(pos_edges)
    neg_graph_stats = enhanced_component_stats(neg_edges)

    chaining_df = pd.concat(
        [
            build_chaining_diagnostics(
                pos_groups_df, positives, pos_candidates,
                relationship_threshold=POSITIVE_LEAKAGE_THRESHOLD,
                leakage_class="POSITIVE",
            ),
            build_chaining_diagnostics(
                neg_groups_df, negatives, neg_candidates,
                relationship_threshold=NEGATIVE_LEAKAGE_THRESHOLD,
                leakage_class="NEGATIVE",
            ),
        ],
        ignore_index=True,
    )

    semantic_conflicts = build_negative_semantic_conflicts_report(
        neg_candidates, NEGATIVE_LEAKAGE_THRESHOLD, project_root
    )

    suspicious = chaining_df[chaining_df["suspicious_weak_edge_chaining"] == True]  # noqa: E712
    critical_chaining = bool(len(suspicious[suspicious["node_count"] >= 50]) > 0)

    pos_groups_enriched = pos_groups_df.copy()
    pos_groups_enriched["class"] = "POSITIVE"
    pos_groups_enriched["policy_version"] = LEAKAGE_POLICY_VERSION
    pos_groups_enriched["threshold"] = POSITIVE_LEAKAGE_THRESHOLD
    pos_groups_enriched["candidate_generation_version"] = POSITIVE_CANDIDATE_MECHANISM

    neg_groups_enriched = neg_groups_df.copy()
    neg_groups_enriched["class"] = "NEGATIVE"
    neg_groups_enriched["policy_version"] = LEAKAGE_POLICY_VERSION
    neg_groups_enriched["threshold"] = NEGATIVE_LEAKAGE_THRESHOLD
    neg_groups_enriched["candidate_generation_version"] = NEGATIVE_CANDIDATE_MECHANISM

    neg_lookup = negatives.set_index("source_record_id", drop=False)
    neg_groups_enriched["subtype_distribution"] = neg_groups_enriched["member_source_record_ids"].map(
        lambda members: json.dumps(
            dict(
                Counter(
                    negative_subtype(neg_lookup.loc[m, "semantic_class"])
                    for m in members.split("|")
                    if m in neg_lookup.index
                )
            ),
            sort_keys=True,
        )
    )

    pos_lookup = positives.set_index("source_record_id", drop=False)
    pos_groups_enriched["pool_distribution"] = pos_groups_enriched["member_source_record_ids"].map(
        lambda members: json.dumps(
            dict(
                Counter(
                    positive_pool_label(pos_lookup.loc[m]) or "OTHER"
                    for m in members.split("|")
                    if m in pos_lookup.index
                )
            ),
            sort_keys=True,
        )
    )

    members_rows: list[dict[str, Any]] = []
    for group in pos_group_rows + neg_group_rows:
        lg_class = "POSITIVE" if group["leakage_group_id"].startswith("POS_") else "NEGATIVE"
        for mid in group["member_source_record_ids"].split("|"):
            members_rows.append(
                {
                    "leakage_group_id": group["leakage_group_id"],
                    "leakage_group_class": lg_class,
                    "source_record_id": mid,
                    "group_size": group["group_size"],
                    "policy_version": LEAKAGE_POLICY_VERSION,
                }
            )
    members_df = pd.DataFrame(members_rows)

    summary_rows = [pos_diag, neg_diag]
    summary_df = pd.DataFrame(summary_rows)

    size_distribution_rows: list[dict[str, Any]] = []
    for diag, assignment in [(pos_diag, pos_assignment), (neg_diag, neg_assignment)]:
        sizes = Counter(assignment.values())
        for gid, size in sizes.items():
            size_distribution_rows.append(
                {
                    "leakage_group_id": gid,
                    "leakage_group_class": diag["leakage_group_class"],
                    "group_size": size,
                }
            )
    size_distribution_df = pd.DataFrame(size_distribution_rows)

    invariants = assert_integration_invariants(
        records,
        positives,
        neg_universe=negatives,
        pos_assignment=pos_assignment,
        neg_assignment=neg_assignment,
        pre_manifest=pre_manifest,
        frozen_hashes_before=frozen_hashes_before,
        project_root=project_root,
    )

    real_pool = int(
        (
            (positives["source_dataset"] == "nazario")
            & (positives["semantic_class"] == "phishing")
        ).sum()
    )
    supp_pool = int((positives["source_dataset"] == "phishfuzzer_original_seed_v1").sum())

    integration_summary = {
        "integration_version": LEAKAGE_POLICY_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - start, 3),
        "pre_integration_manifest": pre_manifest,
        "frozen_evidence_verification": frozen_evidence,
        "positive_policy": {
            "experiment": "EXP_EMAIL_02",
            "relationship_threshold": POSITIVE_LEAKAGE_THRESHOLD,
            "candidate_mechanism": POSITIVE_CANDIDATE_MECHANISM,
            "candidate_parameters": POSITIVE_CANDIDATE_PARAMS,
            "candidate_floor_jaccard": CANDIDATE_FLOOR_JACCARD,
        },
        "negative_policy": {
            "experiment": "EXP_EMAIL_03",
            "relationship_threshold": NEGATIVE_LEAKAGE_THRESHOLD,
            "candidate_mechanism": NEGATIVE_CANDIDATE_MECHANISM,
            "candidate_parameters": NEGATIVE_CANDIDATE_PARAMS,
            "candidate_floor_jaccard": CANDIDATE_FLOOR_JACCARD,
            "candidate_generation_runtime_seconds": round(neg_candidate_runtime, 3),
        },
        "nazario_system_artifact": {
            "source_record_id": NAZARIO_SYSTEM_ARTIFACT_RECORD,
            "disposition": "EXCLUDED",
            "primary_disposition_reason": "SYSTEM_ARTIFACT",
            "evidence": EXP02_SYSTEM_ARTIFACT_REVIEW_REL,
        },
        "positive_eligible_pool": int(len(positives)),
        "negative_eligible_pool": int(len(negatives)),
        "real_phishing_pool": real_pool,
        "supplementary_phishing_pool": supp_pool,
        "positive_leakage_groups": pos_diag,
        "negative_leakage_groups": neg_diag,
        "positive_graph_stats": pos_graph_stats,
        "negative_graph_stats": neg_graph_stats,
        "ham_spam_semantic_conflict_pairs_at_threshold": int(len(semantic_conflicts)),
        "transitive_chaining_suspicious_count": int(len(suspicious)),
        "critical_chaining_blocker": critical_chaining,
        "invariants": invariants,
        "leakage_group_semantics": (
            "LEAKAGE_GROUP denotes partition-safety grouping under validated content/template "
            "similarity policies. Groups are not claims of real-world campaign attribution."
        ),
    }

    integration_summary = _json_safe(integration_summary)

    if write_outputs:
        processed_dir = project_root / "datasets/processed/emails"
        reports_dir = project_root / "reports/email_preprocessing"
        processed_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        groups_combined = pd.concat([pos_groups_enriched, neg_groups_enriched], ignore_index=True)
        groups_path = processed_dir / "email_leakage_groups_v1_working.csv"
        members_path = processed_dir / "email_leakage_group_members_v1_working.csv"
        groups_combined.to_csv(groups_path, index=False)
        members_df.to_csv(members_path, index=False)

        summary_df.to_csv(reports_dir / "leakage_group_summary.csv", index=False)
        size_distribution_df.to_csv(reports_dir / "leakage_group_size_distribution.csv", index=False)
        chaining_df.to_csv(reports_dir / "leakage_group_chaining_diagnostics.csv", index=False)
        semantic_conflicts.to_csv(reports_dir / "negative_label_semantic_conflicts.csv", index=False)

        integration_summary["artifact_sha256"] = {
            "email_leakage_groups_v1_working.csv": sha256_file(groups_path),
            "email_leakage_group_members_v1_working.csv": sha256_file(members_path),
        }

        write_integration_summary_markdown(project_root, integration_summary, pos_groups_enriched, neg_groups_enriched)

        with (reports_dir / "leakage_policy_integration_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(integration_summary, handle, indent=2, ensure_ascii=True, default=str)

    return records, integration_summary


def write_integration_summary_markdown(
    project_root: Path,
    summary: dict[str, Any],
    pos_groups: pd.DataFrame,
    neg_groups: pd.DataFrame,
) -> None:
    pos = summary["positive_leakage_groups"]
    neg = summary["negative_leakage_groups"]
    pos_policy = summary["positive_policy"]
    neg_policy = summary["negative_policy"]
    pre = summary["pre_integration_manifest"]
    review_required = summary["invariants"]["review_required_count"]

    top_pos = pos_groups.nlargest(5, "group_size")[
        ["leakage_group_id", "group_size", "source_distribution", "pool_distribution"]
    ]
    top_neg = neg_groups.nlargest(5, "group_size")[
        ["leakage_group_id", "group_size", "source_distribution", "subtype_distribution"]
    ]

    blockers: list[str] = []
    if summary.get("critical_chaining_blocker"):
        blockers.append(
            "Large leakage group with suspicious weak-edge transitive chaining requires methodological review"
        )

    documented: list[str] = []
    if summary["ham_spam_semantic_conflict_pairs_at_threshold"] > 0:
        documented.append(
            "HAM/SPAM semantic conflicts documented at negative relationship threshold; labels preserved"
        )

    if blockers or review_required != 0:
        readiness = "NOTEBOOK02_INTEGRATION_COMPLETE_WITH_DOCUMENTED_BLOCKERS"
    else:
        readiness = "NOTEBOOK02_READY_FOR_CORPUS_V1_DESIGN"

    content = f"""# Leakage Policy Integration Summary

**Integration version:** `{summary['integration_version']}`  
**Execution (UTC):** {summary['execution_timestamp_utc']}

## Leakage group semantics

{summary['leakage_group_semantics']}

## Pre-integration manifest verification

| Field | Value |
|-------|------:|
| Path | `{pre['path']}` |
| Rows | {pre['row_count']} |
| Unique source_record_id | {pre['unique_source_record_id']} |
| SHA-256 | `{pre['sha256']}` |
| Matches documented prior | {pre['sha256_matches_documented_prior']} |

## A. EXP02 positive policy integrated

| Parameter | Value |
|-----------|-------|
| Relationship threshold (Jaccard) | **{pos_policy['relationship_threshold']}** |
| Candidate mechanism | `{pos_policy['candidate_mechanism']}` |
| Candidate parameters | `{json.dumps(pos_policy['candidate_parameters'])}` |
| EXP02 recall status | `{summary['frozen_evidence_verification']['exp02_recall_status']}` |

## D. EXP03 negative policy integrated

| Parameter | Value |
|-----------|-------|
| Relationship threshold (Jaccard) | **{neg_policy['relationship_threshold']}** |
| Candidate mechanism | `{neg_policy['candidate_mechanism']}` |
| Candidate parameters | `{json.dumps(neg_policy['candidate_parameters'])}` |
| EXP03 recall status | `{summary['frozen_evidence_verification']['exp03_recall_status']}` |

## G. Nazario system-artifact resolution

Record `{summary['nazario_system_artifact']['source_record_id']}` excluded with reason
`{summary['nazario_system_artifact']['primary_disposition_reason']}` per EXP02
`{summary['nazario_system_artifact']['evidence']}`.

## Pool counts after integration

| Pool | Count |
|------|------:|
| Positive eligible (REAL + SUPPLEMENTARY) | {summary['positive_eligible_pool']} |
| REAL_PHISHING_POOL (Nazario) | {summary['real_phishing_pool']} |
| SUPPLEMENTARY_PHISHING_POOL (PhishFuzzer CLEAR) | {summary['supplementary_phishing_pool']} |
| Negative eligible | {summary['negative_eligible_pool']} |

## Leakage group statistics

### Positive

| Metric | Value |
|--------|------:|
| Leakage groups | {pos['total_leakage_groups']} |
| Singleton groups | {pos['singleton_groups']} |
| Non-singleton groups | {pos['non_singleton_groups']} |
| Largest group | {pos['largest_group']} |
| Median group size | {pos['median_group_size']} |

### Negative

| Metric | Value |
|--------|------:|
| Leakage groups | {neg['total_leakage_groups']} |
| Singleton groups | {neg['singleton_groups']} |
| Non-singleton groups | {neg['non_singleton_groups']} |
| Largest group | {neg['largest_group']} |
| Median group size | {neg['median_group_size']} |

## Largest positive groups (top 5)

```
{top_pos.to_string(index=False)}
```

## Largest negative groups (top 5)

```
{top_neg.to_string(index=False)}
```

## N. Remaining REVIEW_REQUIRED

Count: **{review_required}**

## O. Methodological blockers

{chr(10).join(f'- {b}' for b in blockers) if blockers else '- None identified for integration stage'}

## O2. Documented follow-up items (non-blocking for Corpus v1 design)

{chr(10).join(f'- {d}' for d in documented) if documented else '- None'}

## P. Corpus v1 readiness

**Status:** `{readiness}`

Corpus v1 freeze and train/validation/test splits were **not** created in this integration stage.
"""
    (project_root / "reports/email_preprocessing/leakage_policy_integration_summary.md").write_text(
        content, encoding="utf-8"
    )
