"""Controlled freeze of Email Corpus v1 partitions from approved Notebook 04 assignment."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from email_pipeline.partition_design import (
    BINARY_NEGATIVE,
    BINARY_POSITIVE,
    CORPUS_MANIFEST_REL,
    CORPUS_REL,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_LARGEST_NEG_GROUP,
    EXPECTED_LARGEST_POS_GROUP,
    EXPECTED_MANIFEST_SHA256,
    EXPECTED_NEGATIVE,
    EXPECTED_NEG_GROUPS,
    EXPECTED_POSITIVE,
    EXPECTED_POS_GROUPS,
    EXPECTED_TOTAL,
    PARTITIONS,
    REPORT_DIR_REL,
    load_frozen_corpus,
    verify_corpus_v1,
)
from email_pipeline.preprocessing import sha256_file

PARTITION_VERSION = "email_partition_v1"
PARTITION_FREEZE_STATUS = "FROZEN"
CORPUS_VERSION = "email_corpus_v1"
PARTITION_STRATEGY = "leakage_group_atomic_stratified"
APPROVED_STRATEGY_NAME = "70_15_15"
APPROVED_SEED = 42
TARGET_TRAIN_PCT = 0.70
TARGET_VALIDATION_PCT = 0.15
TARGET_TEST_PCT = 0.15

PROPOSED_ASSIGNMENT_REL = f"{REPORT_DIR_REL}/proposed_partition_assignment.csv"
DESIGN_SUMMARY_REL = f"{REPORT_DIR_REL}/partition_design_summary.json"

PARTITIONS_REL = "datasets/processed/emails/email_corpus_v1_partitions.csv"
PARTITION_MANIFEST_REL = "datasets/processed/emails/email_corpus_v1_partition_manifest.json"
TRAIN_REL = "datasets/processed/emails/splits/email_corpus_v1_train.csv"
VALIDATION_REL = "datasets/processed/emails/splits/email_corpus_v1_validation.csv"
TEST_REL = "datasets/processed/emails/splits/email_corpus_v1_test.csv"

FREEZE_REPORT_REL = f"{REPORT_DIR_REL}/partition_v1_freeze_report.md"
FREEZE_SUMMARY_REL = f"{REPORT_DIR_REL}/partition_v1_freeze_summary.json"
COMPOSITION_REL = f"{REPORT_DIR_REL}/partition_v1_composition.csv"
LEAKAGE_AUDIT_REL = f"{REPORT_DIR_REL}/partition_v1_leakage_audit.csv"

EXPECTED_TRAIN_TOTAL = 45214
EXPECTED_VALIDATION_TOTAL = 9689
EXPECTED_TEST_TOTAL = 9689
EXPECTED_TRAIN_PHISHING = 1045
EXPECTED_VALIDATION_PHISHING = 224
EXPECTED_TEST_PHISHING = 224
EXPECTED_TRAIN_NON_PHISHING = 44169
EXPECTED_VALIDATION_NON_PHISHING = 9465
EXPECTED_TEST_NON_PHISHING = 9465

EXPECTED_TRAIN_POS_GROUPS = 795
EXPECTED_VALIDATION_POS_GROUPS = 182
EXPECTED_TEST_POS_GROUPS = 167
EXPECTED_TRAIN_NEG_GROUPS = 35886
EXPECTED_VALIDATION_NEG_GROUPS = 7976
EXPECTED_TEST_NEG_GROUPS = 7693

PARTITION_ASSIGNMENT_COLUMNS = [
    "source_record_id",
    "binary_label",
    "partition",
    "leakage_group_id",
    "leakage_group_class",
    "leakage_group_size",
    "corpus_version",
    "partition_version",
    "partition_strategy",
    "partition_seed",
    "partition_freeze_status",
]

PARTITION_METADATA_COLUMNS = [
    "partition",
    "partition_version",
    "partition_strategy",
    "partition_seed",
    "partition_freeze_status",
]


class PartitionFreezeError(Exception):
    """Raised when partition freeze invariants fail."""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise PartitionFreezeError(f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_notebook04_design(project_root: Path) -> dict[str, Any]:
    summary_path = project_root / DESIGN_SUMMARY_REL
    design = _load_json(summary_path)

    final_status = design.get("final_status")
    rec = design.get("recommendation", {})
    if final_status != "PARTITION_DESIGN_COMPLETE_FREEZE_PENDING":
        raise PartitionFreezeError(
            f"Notebook 04 status is not approved for freeze: {final_status}"
        )
    if rec.get("recommended_strategy") != APPROVED_STRATEGY_NAME:
        raise PartitionFreezeError(
            f"Recommended strategy mismatch: {rec.get('recommended_strategy')}"
        )
    if int(rec.get("recommended_seed", -1)) != APPROVED_SEED:
        raise PartitionFreezeError(
            f"Recommended seed mismatch: {rec.get('recommended_seed')}"
        )

    proposed_path = project_root / PROPOSED_ASSIGNMENT_REL
    if not proposed_path.exists():
        raise PartitionFreezeError(f"Proposed assignment missing: {proposed_path}")

    return {
        "design_summary_path": DESIGN_SUMMARY_REL,
        "design_summary_sha256": sha256_file(summary_path),
        "final_status": final_status,
        "recommended_strategy": rec.get("recommended_strategy"),
        "recommended_seed": rec.get("recommended_seed"),
        "proposed_assignment_path": PROPOSED_ASSIGNMENT_REL,
        "proposed_assignment_sha256": sha256_file(proposed_path),
    }


def load_proposed_assignment(project_root: Path) -> pd.DataFrame:
    path = project_root / PROPOSED_ASSIGNMENT_REL
    return pd.read_csv(path, low_memory=False)


def verify_proposed_assignment(
    corpus: pd.DataFrame,
    proposed: pd.DataFrame,
) -> dict[str, Any]:
    errors: list[str] = []

    if not (proposed["partition_strategy"] == APPROVED_STRATEGY_NAME).all():
        errors.append("proposed assignment contains non-approved strategy values")
    if not (proposed["partition_seed"] == APPROVED_SEED).all():
        errors.append("proposed assignment contains non-approved seed values")

    status_values = set(proposed["assignment_status"].astype(str).unique())
    if status_values != {"PROPOSED_NOT_FROZEN"}:
        errors.append(f"unexpected assignment_status values: {status_values}")

    corpus_ids = set(corpus["source_record_id"].astype(str))
    proposed_ids = set(proposed["source_record_id"].astype(str))
    if proposed_ids != corpus_ids:
        missing = corpus_ids - proposed_ids
        extra = proposed_ids - corpus_ids
        if missing:
            errors.append(f"missing corpus records in proposed assignment: {len(missing)}")
        if extra:
            errors.append(f"unknown record IDs in proposed assignment: {len(extra)}")

    if proposed["source_record_id"].nunique() != len(proposed):
        errors.append("duplicate source_record_id in proposed assignment")

    partition_values = set(proposed["partition_proposed"].astype(str).unique())
    if partition_values != set(PARTITIONS):
        errors.append(f"invalid partition values: {partition_values}")

    merged = corpus.merge(
        proposed[["source_record_id", "partition_proposed"]],
        on="source_record_id",
        how="inner",
        validate="one_to_one",
    )
    merged["partition"] = merged["partition_proposed"]

    for part in PARTITIONS:
        sub = merged[merged["partition"] == part]
        counts = {
            "total": len(sub),
            "phishing": int((sub["binary_label"] == BINARY_POSITIVE).sum()),
            "non_phishing": int((sub["binary_label"] == BINARY_NEGATIVE).sum()),
        }
        expected = {
            "TRAIN": {
                "total": EXPECTED_TRAIN_TOTAL,
                "phishing": EXPECTED_TRAIN_PHISHING,
                "non_phishing": EXPECTED_TRAIN_NON_PHISHING,
            },
            "VALIDATION": {
                "total": EXPECTED_VALIDATION_TOTAL,
                "phishing": EXPECTED_VALIDATION_PHISHING,
                "non_phishing": EXPECTED_VALIDATION_NON_PHISHING,
            },
            "TEST": {
                "total": EXPECTED_TEST_TOTAL,
                "phishing": EXPECTED_TEST_PHISHING,
                "non_phishing": EXPECTED_TEST_NON_PHISHING,
            },
        }[part]
        for key, exp in expected.items():
            if counts[key] != exp:
                errors.append(f"{part} {key} {counts[key]} != expected {exp}")

    group_partition = merged.groupby("leakage_group_id")["partition"].nunique()
    split_groups = int((group_partition > 1).sum())
    if split_groups:
        errors.append(f"leakage groups crossing partitions: {split_groups}")

    pos_groups = merged[merged["binary_label"] == BINARY_POSITIVE].groupby("leakage_group_id")[
        "partition"
    ].nunique()
    neg_groups = merged[merged["binary_label"] == BINARY_NEGATIVE].groupby("leakage_group_id")[
        "partition"
    ].nunique()
    if (pos_groups > 1).any():
        errors.append("positive leakage groups cross partitions")
    if (neg_groups > 1).any():
        errors.append("negative leakage groups cross partitions")

    mixed_groups = merged.groupby("leakage_group_id")["binary_label"].nunique()
    if (mixed_groups > 1).any():
        errors.append("mixed-class leakage groups detected")

    train_groups = set(
        merged[merged["partition"] == "TRAIN"]["leakage_group_id"].astype(str).unique()
    )
    val_groups = set(
        merged[merged["partition"] == "VALIDATION"]["leakage_group_id"].astype(str).unique()
    )
    test_groups = set(
        merged[merged["partition"] == "TEST"]["leakage_group_id"].astype(str).unique()
    )

    intersections = {
        "train_validation": len(train_groups & val_groups),
        "train_test": len(train_groups & test_groups),
        "validation_test": len(val_groups & test_groups),
    }
    for name, count in intersections.items():
        if count:
            errors.append(f"leakage-group intersection {name}: {count}")

    record_sets = {
        part: set(merged.loc[merged["partition"] == part, "source_record_id"].astype(str))
        for part in PARTITIONS
    }
    record_intersections = {
        "train_validation": len(record_sets["TRAIN"] & record_sets["VALIDATION"]),
        "train_test": len(record_sets["TRAIN"] & record_sets["TEST"]),
        "validation_test": len(record_sets["VALIDATION"] & record_sets["TEST"]),
    }
    for name, count in record_intersections.items():
        if count:
            errors.append(f"record intersection {name}: {count}")

    if errors:
        raise PartitionFreezeError("Proposed assignment verification failed:\n" + "\n".join(errors))

    return {
        "verification_status": "PASS",
        "record_count": int(len(merged)),
        "partition_counts": {
            part: int((merged["partition"] == part).sum()) for part in PARTITIONS
        },
        "class_counts": {
            part: {
                "PHISHING": int(
                    (merged[(merged["partition"] == part) & (merged["binary_label"] == BINARY_POSITIVE)].shape[0])
                ),
                "NON_PHISHING": int(
                    (merged[(merged["partition"] == part) & (merged["binary_label"] == BINARY_NEGATIVE)].shape[0])
                ),
            }
            for part in PARTITIONS
        },
        "leakage_group_intersections": intersections,
        "record_intersections": record_intersections,
        "positive_group_counts": {
            part: int(
                merged[(merged["partition"] == part) & (merged["binary_label"] == BINARY_POSITIVE)][
                    "leakage_group_id"
                ].nunique()
            )
            for part in PARTITIONS
        },
        "negative_group_counts": {
            part: int(
                merged[(merged["partition"] == part) & (merged["binary_label"] == BINARY_NEGATIVE)][
                    "leakage_group_id"
                ].nunique()
            )
            for part in PARTITIONS
        },
    }


def build_partition_assignment(
    corpus: pd.DataFrame,
    proposed: pd.DataFrame,
) -> pd.DataFrame:
    merged = corpus.merge(
        proposed[["source_record_id", "partition_proposed"]],
        on="source_record_id",
        how="inner",
        validate="one_to_one",
    )
    assignment = pd.DataFrame(
        {
            "source_record_id": merged["source_record_id"],
            "binary_label": merged["binary_label"],
            "partition": merged["partition_proposed"],
            "leakage_group_id": merged["leakage_group_id"],
            "leakage_group_class": merged["leakage_group_class"],
            "leakage_group_size": merged["leakage_group_size"],
            "corpus_version": CORPUS_VERSION,
            "partition_version": PARTITION_VERSION,
            "partition_strategy": PARTITION_STRATEGY,
            "partition_seed": APPROVED_SEED,
            "partition_freeze_status": PARTITION_FREEZE_STATUS,
        }
    )
    assignment = assignment.sort_values(["partition", "source_record_id"]).reset_index(drop=True)
    return assignment


def build_split_datasets(
    corpus: pd.DataFrame,
    assignment: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    merged = corpus.merge(
        assignment[["source_record_id", "partition"]],
        on="source_record_id",
        how="inner",
        validate="one_to_one",
    )
    merged["partition_version"] = PARTITION_VERSION
    merged["partition_strategy"] = PARTITION_STRATEGY
    merged["partition_seed"] = APPROVED_SEED
    merged["partition_freeze_status"] = PARTITION_FREEZE_STATUS

    splits: dict[str, pd.DataFrame] = {}
    for part in PARTITIONS:
        sub = merged[merged["partition"] == part].copy()
        sub = sub.sort_values("source_record_id").reset_index(drop=True)
        splits[part] = sub
    return splits


def compute_composition(
    assignment: pd.DataFrame,
    corpus: pd.DataFrame,
) -> pd.DataFrame:
    merged = assignment.merge(
        corpus[
            [
                "source_record_id",
                "source_dataset",
                "positive_pool",
                "negative_subtype",
            ]
        ],
        on="source_record_id",
        how="left",
        validate="one_to_one",
    )
    rows: list[dict[str, Any]] = []
    for part in PARTITIONS:
        sub = merged[merged["partition"] == part]
        total = len(sub)
        pos = int((sub["binary_label"] == BINARY_POSITIVE).sum())
        neg = int((sub["binary_label"] == BINARY_NEGATIVE).sum())
        rows.append(
            {
                "partition": part,
                "metric": "records",
                "category": "TOTAL",
                "count": total,
                "partition_pct": round(total / len(merged), 6),
            }
        )
        rows.append(
            {
                "partition": part,
                "metric": "class",
                "category": "PHISHING",
                "count": pos,
                "partition_pct": round(pos / total, 6) if total else None,
            }
        )
        rows.append(
            {
                "partition": part,
                "metric": "class",
                "category": "NON_PHISHING",
                "count": neg,
                "partition_pct": round(neg / total, 6) if total else None,
            }
        )
        rows.append(
            {
                "partition": part,
                "metric": "positive_groups",
                "category": "PHISHING",
                "count": int(
                    sub[sub["binary_label"] == BINARY_POSITIVE]["leakage_group_id"].nunique()
                ),
                "partition_pct": None,
            }
        )
        rows.append(
            {
                "partition": part,
                "metric": "negative_groups",
                "category": "NON_PHISHING",
                "count": int(
                    sub[sub["binary_label"] == BINARY_NEGATIVE]["leakage_group_id"].nunique()
                ),
                "partition_pct": None,
            }
        )
        for source, cnt in sub["source_dataset"].value_counts().items():
            rows.append(
                {
                    "partition": part,
                    "metric": "source",
                    "category": str(source),
                    "count": int(cnt),
                    "partition_pct": round(cnt / total, 6),
                }
            )
        pos_sub = sub[sub["binary_label"] == BINARY_POSITIVE]
        for pool, cnt in pos_sub["positive_pool"].fillna("").replace("", "NA").value_counts().items():
            rows.append(
                {
                    "partition": part,
                    "metric": "positive_pool",
                    "category": str(pool),
                    "count": int(cnt),
                    "partition_pct": round(cnt / len(pos_sub), 6) if len(pos_sub) else None,
                }
            )
        neg_sub = sub[sub["binary_label"] == BINARY_NEGATIVE]
        for subtype, cnt in neg_sub["negative_subtype"].value_counts().items():
            rows.append(
                {
                    "partition": part,
                    "metric": "negative_subtype",
                    "category": str(subtype),
                    "count": int(cnt),
                    "partition_pct": round(cnt / len(neg_sub), 6) if len(neg_sub) else None,
                }
            )
    return pd.DataFrame(rows)


def compute_leakage_audit(assignment: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_parts = assignment.groupby("leakage_group_id")["partition"].apply(set)
    for gid, parts in group_parts.items():
        rows.append(
            {
                "leakage_group_id": gid,
                "binary_label": assignment.loc[
                    assignment["leakage_group_id"] == gid, "binary_label"
                ].iloc[0],
                "group_size": int(
                    assignment.loc[assignment["leakage_group_id"] == gid, "leakage_group_size"].iloc[0]
                ),
                "partition_count": len(parts),
                "partitions": "|".join(sorted(parts)),
                "cross_partition_violation": len(parts) > 1,
            }
        )
    audit = pd.DataFrame(rows)
    audit = audit.sort_values(["cross_partition_violation", "group_size"], ascending=[False, False])
    return audit


def assert_freeze_invariants(
    corpus: pd.DataFrame,
    assignment: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    corpus_verification: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []

    if len(corpus) != EXPECTED_TOTAL:
        errors.append(f"corpus record_count {len(corpus)} != {EXPECTED_TOTAL}")
    if corpus["source_record_id"].nunique() != EXPECTED_TOTAL:
        errors.append("corpus source_record_id not unique")

    if len(assignment) != EXPECTED_TOTAL:
        errors.append(f"assignment record_count {len(assignment)} != {EXPECTED_TOTAL}")

    split_total = sum(len(splits[p]) for p in PARTITIONS)
    if split_total != EXPECTED_TOTAL:
        errors.append(f"split total {split_total} != {EXPECTED_TOTAL}")

    pos_total = int((assignment["binary_label"] == BINARY_POSITIVE).sum())
    neg_total = int((assignment["binary_label"] == BINARY_NEGATIVE).sum())
    if pos_total != EXPECTED_POSITIVE:
        errors.append(f"PHISHING total {pos_total} != {EXPECTED_POSITIVE}")
    if neg_total != EXPECTED_NEGATIVE:
        errors.append(f"NON_PHISHING total {neg_total} != {EXPECTED_NEGATIVE}")

    if not corpus_verification.get("sha256_matches"):
        errors.append("corpus SHA-256 mismatch")
    if not corpus_verification.get("manifest_sha256_matches"):
        errors.append("corpus manifest SHA-256 mismatch")

    group_parts = assignment.groupby("leakage_group_id")["partition"].nunique()
    if (group_parts > 1).any():
        errors.append("leakage groups appear in multiple partitions")

    mixed = assignment.groupby("leakage_group_id")["binary_label"].nunique()
    if (mixed > 1).any():
        errors.append("mixed-class leakage groups")

    expected_group_counts = {
        "TRAIN": (EXPECTED_TRAIN_POS_GROUPS, EXPECTED_TRAIN_NEG_GROUPS),
        "VALIDATION": (EXPECTED_VALIDATION_POS_GROUPS, EXPECTED_VALIDATION_NEG_GROUPS),
        "TEST": (EXPECTED_TEST_POS_GROUPS, EXPECTED_TEST_NEG_GROUPS),
    }
    for part in PARTITIONS:
        sub = assignment[assignment["partition"] == part]
        pos_g = sub[sub["binary_label"] == BINARY_POSITIVE]["leakage_group_id"].nunique()
        neg_g = sub[sub["binary_label"] == BINARY_NEGATIVE]["leakage_group_id"].nunique()
        exp_pos, exp_neg = expected_group_counts[part]
        if pos_g != exp_pos:
            errors.append(f"{part} positive groups {pos_g} != {exp_pos}")
        if neg_g != exp_neg:
            errors.append(f"{part} negative groups {neg_g} != {exp_neg}")

    if errors:
        raise PartitionFreezeError("Freeze invariant failures:\n" + "\n".join(errors))

    return {
        "invariants_passed": True,
        "total_records": EXPECTED_TOTAL,
        "unique_source_record_ids": EXPECTED_TOTAL,
        "train_validation_test_sum": split_total,
        "phishing_total": pos_total,
        "non_phishing_total": neg_total,
        "every_record_exactly_one_partition": True,
        "every_leakage_group_exactly_one_partition": True,
        "no_train_validation_leakage_groups": True,
        "no_train_test_leakage_groups": True,
        "no_validation_test_leakage_groups": True,
        "no_mixed_positive_negative_leakage_groups": True,
        "corpus_unmodified": True,
        "no_balancing": True,
        "no_model_training": True,
    }


def reproducibility_check(
    corpus: pd.DataFrame,
    proposed: pd.DataFrame,
    frozen_assignment: pd.DataFrame,
    frozen_splits: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    a = build_partition_assignment(corpus, proposed)
    b = build_partition_assignment(corpus, proposed)
    splits_a = build_split_datasets(corpus, a)
    splits_b = build_split_datasets(corpus, b)

    assignment_hash_a = hashlib.sha256(a.to_csv(index=False).encode("utf-8")).hexdigest()
    assignment_hash_b = hashlib.sha256(b.to_csv(index=False).encode("utf-8")).hexdigest()

    split_hashes_a = {
        part: hashlib.sha256(splits_a[part].to_csv(index=False).encode("utf-8")).hexdigest()
        for part in PARTITIONS
    }
    split_hashes_b = {
        part: hashlib.sha256(splits_b[part].to_csv(index=False).encode("utf-8")).hexdigest()
        for part in PARTITIONS
    }

    frozen_assignment_hash = hashlib.sha256(
        frozen_assignment.to_csv(index=False).encode("utf-8")
    ).hexdigest()
    frozen_split_hashes = {
        part: hashlib.sha256(frozen_splits[part].to_csv(index=False).encode("utf-8")).hexdigest()
        for part in PARTITIONS
    }

    assignment_identical = a.equals(frozen_assignment)
    split_identical = all(splits_a[p].equals(frozen_splits[p]) for p in PARTITIONS)

    return {
        "deterministic_assignment_rebuild": a.equals(b),
        "deterministic_split_rebuild": all(splits_a[p].equals(splits_b[p]) for p in PARTITIONS),
        "rebuild_matches_frozen_assignment": assignment_identical,
        "rebuild_matches_frozen_splits": split_identical,
        "assignment_hash_rebuild": assignment_hash_a,
        "assignment_hash_rebuild_run2": assignment_hash_b,
        "assignment_hash_frozen": frozen_assignment_hash,
        "assignment_hashes_identical": assignment_hash_a == frozen_assignment_hash,
        "split_hashes_rebuild": split_hashes_a,
        "split_hashes_frozen": frozen_split_hashes,
        "split_hashes_identical": split_hashes_a == frozen_split_hashes,
        "status": "PASS"
        if assignment_identical and split_identical and assignment_hash_a == frozen_assignment_hash
        else "FAIL",
    }


def git_provenance(project_root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {
            "git_commit": commit,
            "git_dirty_status": bool(dirty),
            "git_dirty_files_count": len([ln for ln in dirty.splitlines() if ln.strip()]),
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_commit": None, "git_dirty_status": None, "note": "Git metadata unavailable"}


def write_freeze_report(
    project_root: Path,
    *,
    design_info: dict[str, Any],
    proposed_verification: dict[str, Any],
    invariants: dict[str, Any],
    repro: dict[str, Any],
    manifest_info: dict[str, Any],
) -> None:
    rec_rationale = _load_json(project_root / DESIGN_SUMMARY_REL)["recommendation"][
        "selection_rationale"
    ]
    content = f"""# Email Corpus v1 — Partition v1 Freeze Report

**Partition version:** `{PARTITION_VERSION}`  
**Corpus version:** `{CORPUS_VERSION}`  
**Freeze status:** `{PARTITION_FREEZE_STATUS}`  
**Created (UTC):** {datetime.now(timezone.utc).isoformat()}

## Purpose

This freeze materialises the approved Notebook 04 leakage-safe partition design as immutable
train/validation/test artifacts. The split is for evaluation integrity, not class balancing.

## Selected design

| Parameter | Value |
|-----------|-------|
| Strategy | {APPROVED_STRATEGY_NAME} ({int(TARGET_TRAIN_PCT * 100)} / {int(TARGET_VALIDATION_PCT * 100)} / {int(TARGET_TEST_PCT * 100)}) |
| Seed | {APPROVED_SEED} |
| Atomic unit | `leakage_group_id` |
| Mechanism | {PARTITION_STRATEGY} |

### Why 70/15/15

{rec_rationale}

This proportion was selected for Email Corpus v1 based on Notebook 04 empirical evaluation.
It is not claimed to be universally optimal.

### Why seed 42

Seed 42 was the primary design seed in Notebook 04 and produced stable partition metrics across
the evaluated seed range (42–46). Multiple seeds were assessed for stability before freezing
this assignment.

### Why leakage groups are atomic

Template- and campaign-level similarity can cause near-duplicate messages to share predictive
signal. Splitting individual records while keeping related messages in different partitions would
inflate evaluation metrics. All members of each `leakage_group_id` therefore remain in the same
partition.

## Record and class counts

| Partition | Total | PHISHING | NON_PHISHING | P:N ratio |
|-----------|------:|---------:|-------------:|----------:|
| TRAIN | {EXPECTED_TRAIN_TOTAL} | {EXPECTED_TRAIN_PHISHING} | {EXPECTED_TRAIN_NON_PHISHING} | {round(EXPECTED_TRAIN_NON_PHISHING / EXPECTED_TRAIN_PHISHING, 4)} |
| VALIDATION | {EXPECTED_VALIDATION_TOTAL} | {EXPECTED_VALIDATION_PHISHING} | {EXPECTED_VALIDATION_NON_PHISHING} | {round(EXPECTED_VALIDATION_NON_PHISHING / EXPECTED_VALIDATION_PHISHING, 4)} |
| TEST | {EXPECTED_TEST_TOTAL} | {EXPECTED_TEST_PHISHING} | {EXPECTED_TEST_NON_PHISHING} | {round(EXPECTED_TEST_NON_PHISHING / EXPECTED_TEST_PHISHING, 4)} |

## Leakage-group distribution

| Partition | Positive groups | Negative groups |
|-----------|----------------:|----------------:|
| TRAIN | {EXPECTED_TRAIN_POS_GROUPS} | {EXPECTED_TRAIN_NEG_GROUPS} |
| VALIDATION | {EXPECTED_VALIDATION_POS_GROUPS} | {EXPECTED_VALIDATION_NEG_GROUPS} |
| TEST | {EXPECTED_TEST_POS_GROUPS} | {EXPECTED_TEST_NEG_GROUPS} |

Leakage-group intersections across partitions: all zero.

## Source composition (diagnostic)

Each partition preserves the natural negative-source mix (CEAS-08, Enron, SpamAssassin, Ling)
and positive-source mix (Nazario, PhishFuzzer). See `partition_v1_composition.csv`.

## Positive-pool composition

REAL_PHISHING_POOL and SUPPLEMENTARY_PHISHING_POOL appear in all partitions proportionally.
No leakage group was broken to force pool representation.

## Negative HAM/SPAM composition

HAM/SPAM subtype proportions remain diagnostic only and are preserved approximately across
partitions. See `partition_v1_composition.csv`.

## Test-set isolation policy

The frozen **TEST** partition is untouched final evaluation data. It must not be used for:

- model selection
- feature selection
- hyperparameter tuning
- decision-threshold tuning
- class-ratio selection
- adaptive-learning retraining decisions

**VALIDATION** supports model-selection decisions. **TRAIN** supports fitting and TRAIN-only
experiments (class-ratio and positive-data sufficiency studies).

## Source-shortcut risk

Corpus v1 retains strong source/class association (Nazario/PhishFuzzer → PHISHING;
CEAS/Enron/SpamAssassin/Ling → NON_PHISHING). Leakage-safe partitioning does not remove this
risk. See `source_shortcut_analysis.md`.

## Reproducibility

| Artifact | SHA-256 |
|----------|---------|
| Frozen corpus | `{manifest_info['corpus_sha256']}` |
| Proposed assignment (Notebook 04) | `{design_info['proposed_assignment_sha256']}` |
| Frozen partition assignment | `{manifest_info['partitions_sha256']}` |
| Train split | `{manifest_info['train_sha256']}` |
| Validation split | `{manifest_info['validation_sha256']}` |
| Test split | `{manifest_info['test_sha256']}` |

Reproducibility check status: **{repro['status']}**

## Immutability policy

`email_partition_v1` is immutable after this freeze. Future changes to membership, seed,
proportions, or leakage grouping require a new partition version (e.g. `email_partition_v1_1`
or `email_partition_v2`).

## Known limitations

- Natural class imbalance (~1:42) preserved by design
- Source-shortcut risk remains
- Exact target percentages approximate due to discrete leakage-group sizes
- Positive evaluation subsets (224 per eval partition) support diagnostic evaluation but not
  strong subgroup inference
- Class-ratio and positive-sufficiency experiments deferred to TRAIN-only future stages

## What this freeze represents

- Approved leakage-safe train/validation/test membership for Email Corpus v1
- Basis for feature engineering and baseline model development in later notebooks

## What this freeze does not represent

- Balanced training set
- Final model outcome
- Source-independent evaluation guarantee
"""
    (project_root / FREEZE_REPORT_REL).write_text(content, encoding="utf-8")


def freeze_email_partition_v1(
    project_root: Path,
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    project_root = Path(project_root)

    corpus = load_frozen_corpus(project_root)
    corpus_before_sha = sha256_file(project_root / CORPUS_REL)
    corpus_verification = verify_corpus_v1(project_root, corpus)
    design_info = verify_notebook04_design(project_root)
    proposed = load_proposed_assignment(project_root)
    proposed_verification = verify_proposed_assignment(corpus, proposed)

    assignment = build_partition_assignment(corpus, proposed)
    splits = build_split_datasets(corpus, assignment)
    composition = compute_composition(assignment, corpus)
    leakage_audit = compute_leakage_audit(assignment)

    invariants = assert_freeze_invariants(corpus, assignment, splits, corpus_verification)

    if write_outputs:
        (project_root / "datasets/processed/emails/splits").mkdir(parents=True, exist_ok=True)
        assignment.to_csv(project_root / PARTITIONS_REL, index=False)
        splits["TRAIN"].to_csv(project_root / TRAIN_REL, index=False)
        splits["VALIDATION"].to_csv(project_root / VALIDATION_REL, index=False)
        splits["TEST"].to_csv(project_root / TEST_REL, index=False)
        composition.to_csv(project_root / COMPOSITION_REL, index=False)
        leakage_audit.to_csv(project_root / LEAKAGE_AUDIT_REL, index=False)

    repro = reproducibility_check(corpus, proposed, assignment, splits)

    corpus_after_sha = sha256_file(project_root / CORPUS_REL)
    if corpus_after_sha != corpus_before_sha:
        raise PartitionFreezeError("Frozen corpus SHA changed during partition freeze")

    partitions_sha = sha256_file(project_root / PARTITIONS_REL) if write_outputs else None
    train_sha = sha256_file(project_root / TRAIN_REL) if write_outputs else None
    val_sha = sha256_file(project_root / VALIDATION_REL) if write_outputs else None
    test_sha = sha256_file(project_root / TEST_REL) if write_outputs else None

    actual_props = {
        part: round(len(splits[part]) / EXPECTED_TOTAL, 6) for part in PARTITIONS
    }

    manifest_info = {
        "partition_name": "Email Corpus v1 Partitions",
        "partition_version": PARTITION_VERSION,
        "partition_freeze_status": PARTITION_FREEZE_STATUS,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_version": CORPUS_VERSION,
        "corpus_path": CORPUS_REL,
        "corpus_sha256": corpus_verification["sha256"],
        "corpus_manifest_path": CORPUS_MANIFEST_REL,
        "corpus_manifest_sha256": corpus_verification["manifest_sha256"],
        "partition_strategy": PARTITION_STRATEGY,
        "partition_strategy_name": APPROVED_STRATEGY_NAME,
        "partition_seed": APPROVED_SEED,
        "requested_proportions": {
            "train": TARGET_TRAIN_PCT,
            "validation": TARGET_VALIDATION_PCT,
            "test": TARGET_TEST_PCT,
        },
        "actual_counts": {
            "train": len(splits["TRAIN"]),
            "validation": len(splits["VALIDATION"]),
            "test": len(splits["TEST"]),
            "total": EXPECTED_TOTAL,
        },
        "actual_proportions": {
            "train": actual_props["TRAIN"],
            "validation": actual_props["VALIDATION"],
            "test": actual_props["TEST"],
        },
        "class_counts_by_partition": proposed_verification["class_counts"],
        "leakage_group_counts_by_partition": {
            "positive": proposed_verification["positive_group_counts"],
            "negative": proposed_verification["negative_group_counts"],
        },
        "notebook04_design_reference": design_info,
        "proposed_assignment_path": PROPOSED_ASSIGNMENT_REL,
        "proposed_assignment_sha256": design_info["proposed_assignment_sha256"],
        "partitions_path": PARTITIONS_REL,
        "partitions_sha256": partitions_sha,
        "train_path": TRAIN_REL,
        "train_sha256": train_sha,
        "validation_path": VALIDATION_REL,
        "validation_sha256": val_sha,
        "test_path": TEST_REL,
        "test_sha256": test_sha,
        "integrity_checks": {
            "corpus_verification": corpus_verification,
            "proposed_assignment_verification": proposed_verification,
            "freeze_invariants": invariants,
            "reproducibility_check": repro,
            "corpus_unchanged": corpus_after_sha == corpus_before_sha,
        },
        "test_set_governance": {
            "TEST": "Untouched final evaluation only — no model/threshold/feature/hyperparameter tuning",
            "VALIDATION": "Model-selection and threshold tuning permitted",
            "TRAIN": "Fitting; class-ratio and positive-sufficiency experiments restricted to TRAIN",
        },
        "future_experiments_policy": {
            "class_ratio_experiments": "TRAIN only; VALIDATION/TEST distributions frozen",
            "positive_data_sufficiency": "Vary TRAIN positives only; fixed VALIDATION/TEST",
        },
        "immutability_policy": (
            "email_partition_v1 is immutable; future changes require email_partition_v1_1 or "
            "email_partition_v2"
        ),
        "reproducibility": {
            "python_version": sys.version,
            "platform": platform.platform(),
            **git_provenance(project_root),
        },
    }

    summary = {
        "status": "EMAIL_PARTITION_V1_FROZEN",
        "partition_version": PARTITION_VERSION,
        "corpus_verification": corpus_verification,
        "proposed_assignment_verification": proposed_verification,
        "invariants": invariants,
        "reproducibility_check": repro,
        "artifact_hashes": {
            "corpus_sha256": corpus_verification["sha256"],
            "partitions_sha256": partitions_sha,
            "train_sha256": train_sha,
            "validation_sha256": val_sha,
            "test_sha256": test_sha,
        },
        "partition_counts": proposed_verification["partition_counts"],
        "class_counts": proposed_verification["class_counts"],
        "leakage_group_counts": {
            "positive": proposed_verification["positive_group_counts"],
            "negative": proposed_verification["negative_group_counts"],
        },
        "manifest_path": PARTITION_MANIFEST_REL,
    }

    if write_outputs:
        (project_root / PARTITION_MANIFEST_REL).write_text(
            json.dumps(manifest_info, indent=2), encoding="utf-8"
        )
        write_freeze_report(
            project_root,
            design_info=design_info,
            proposed_verification=proposed_verification,
            invariants=invariants,
            repro=repro,
            manifest_info=manifest_info,
        )
        (project_root / FREEZE_SUMMARY_REL).write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )

    return summary
