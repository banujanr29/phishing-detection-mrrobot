"""Leakage-safe train/validation/test partition design for Email Corpus v1."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from email_pipeline.preprocessing import sha256_file

PARTITION_DESIGN_VERSION = "email_partition_design_v1"
REPORT_DIR_REL = "reports/email_partition_design"

CORPUS_REL = "datasets/processed/emails/email_corpus_v1.csv"
CORPUS_MANIFEST_REL = "datasets/processed/emails/email_corpus_v1_manifest.json"

EXPECTED_CORPUS_SHA256 = (
    "6568ce10c53f65b1a41fb654828ba212ef2d2a6596e6da06beb46a7bdae5e614"
)
EXPECTED_MANIFEST_SHA256 = (
    "727bab7fe2513a895b72a7613c98e1eb5fbe5dcda718e6ada6087bdc3e42579e"
)
EXPECTED_TOTAL = 64592
EXPECTED_POSITIVE = 1493
EXPECTED_NEGATIVE = 63099
EXPECTED_POS_GROUPS = 1144
EXPECTED_NEG_GROUPS = 51555
EXPECTED_LARGEST_POS_GROUP = 26
EXPECTED_LARGEST_NEG_GROUP = 237

BINARY_POSITIVE = "PHISHING"
BINARY_NEGATIVE = "NON_PHISHING"

PARTITIONS = ("TRAIN", "VALIDATION", "TEST")
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_STRATEGIES: list[tuple[str, float, float, float]] = [
    ("70_15_15", 0.70, 0.15, 0.15),
    ("75_12.5_12.5", 0.75, 0.125, 0.125),
    ("80_10_10", 0.80, 0.10, 0.10),
]


class PartitionDesignError(Exception):
    """Raised when Corpus v1 verification or partition invariants fail."""


@dataclass(frozen=True)
class SplitTargets:
    name: str
    train: float
    validation: float
    test: float


def load_frozen_corpus(project_root: Path) -> pd.DataFrame:
    path = project_root / CORPUS_REL
    if not path.exists():
        raise PartitionDesignError(f"Frozen corpus missing: {path}")
    return pd.read_csv(path, low_memory=False)


def verify_corpus_v1(project_root: Path, corpus: pd.DataFrame | None = None) -> dict[str, Any]:
    path = project_root / CORPUS_REL
    manifest_path = project_root / CORPUS_MANIFEST_REL
    corpus = corpus if corpus is not None else load_frozen_corpus(project_root)

    file_sha = sha256_file(path)
    result: dict[str, Any] = {
        "path": CORPUS_REL,
        "sha256": file_sha,
        "row_count": int(len(corpus)),
        "expected_sha256": EXPECTED_CORPUS_SHA256,
        "sha256_matches": file_sha == EXPECTED_CORPUS_SHA256,
    }

    if file_sha != EXPECTED_CORPUS_SHA256:
        raise PartitionDesignError(
            f"CORPUS_V1_INPUT_VERIFICATION_FAILED: SHA mismatch "
            f"expected {EXPECTED_CORPUS_SHA256}, got {file_sha}"
        )

    if manifest_path.exists():
        manifest_sha = sha256_file(manifest_path)
        result["manifest_sha256"] = manifest_sha
        result["manifest_sha256_matches"] = manifest_sha == EXPECTED_MANIFEST_SHA256

    n = len(corpus)
    if n != EXPECTED_TOTAL:
        raise PartitionDesignError(f"CORPUS_V1_INPUT_VERIFICATION_FAILED: row count {n}")
    if corpus["source_record_id"].nunique() != n:
        raise PartitionDesignError("CORPUS_V1_INPUT_VERIFICATION_FAILED: duplicate source_record_id")
    if corpus["binary_label"].isna().any():
        raise PartitionDesignError("CORPUS_V1_INPUT_VERIFICATION_FAILED: missing binary_label")
    if corpus["leakage_group_id"].fillna("").astype(str).str.strip().eq("").any():
        raise PartitionDesignError("CORPUS_V1_INPUT_VERIFICATION_FAILED: missing leakage_group_id")

    class_by_group = corpus.groupby("leakage_group_id")["binary_label"].nunique()
    if (class_by_group > 1).any():
        raise PartitionDesignError("CORPUS_V1_INPUT_VERIFICATION_FAILED: mixed-class leakage group")

    pos = int((corpus["binary_label"] == BINARY_POSITIVE).sum())
    neg = int((corpus["binary_label"] == BINARY_NEGATIVE).sum())
    if pos != EXPECTED_POSITIVE or neg != EXPECTED_NEGATIVE:
        raise PartitionDesignError(
            f"CORPUS_V1_INPUT_VERIFICATION_FAILED: class counts pos={pos} neg={neg}"
        )

    pos_groups = corpus[corpus["binary_label"] == BINARY_POSITIVE]["leakage_group_id"].nunique()
    neg_groups = corpus[corpus["binary_label"] == BINARY_NEGATIVE]["leakage_group_id"].nunique()
    pos_largest = int(corpus[corpus["binary_label"] == BINARY_POSITIVE].groupby("leakage_group_id").size().max())
    neg_largest = int(corpus[corpus["binary_label"] == BINARY_NEGATIVE].groupby("leakage_group_id").size().max())

    checks = {
        "positive_groups": int(pos_groups) == EXPECTED_POS_GROUPS,
        "negative_groups": int(neg_groups) == EXPECTED_NEG_GROUPS,
        "largest_positive_group": pos_largest == EXPECTED_LARGEST_POS_GROUP,
        "largest_negative_group": neg_largest == EXPECTED_LARGEST_NEG_GROUP,
    }
    if not all(checks.values()):
        raise PartitionDesignError(
            f"CORPUS_V1_INPUT_VERIFICATION_FAILED: group stats mismatch {checks}"
        )

    result.update(
        {
            "positive_count": pos,
            "negative_count": neg,
            "positive_leakage_groups": int(pos_groups),
            "negative_leakage_groups": int(neg_groups),
            "largest_positive_group": pos_largest,
            "largest_negative_group": neg_largest,
            "verification_status": "PASS",
        }
    )
    return result


def _group_order_key(group_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()
    return digest


def build_leakage_group_summary(corpus: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for gid, grp in corpus.groupby("leakage_group_id", sort=False):
        sources = Counter(grp["source_dataset"].astype(str))
        subtypes = Counter(grp["negative_subtype"].fillna("").astype(str))
        pools = Counter(grp["positive_pool"].fillna("").astype(str))
        binary = grp["binary_label"].iloc[0]
        rows.append(
            {
                "leakage_group_id": gid,
                "binary_label": binary,
                "group_size": int(len(grp)),
                "source_distribution": json.dumps(dict(sources), sort_keys=True),
                "dominant_source": sources.most_common(1)[0][0],
                "negative_subtype_distribution": json.dumps(
                    {k: v for k, v in subtypes.items() if k}, sort_keys=True
                ),
                "positive_pool_distribution": json.dumps(
                    {k: v for k, v in pools.items() if k}, sort_keys=True
                ),
                "dominant_positive_pool": pools.most_common(1)[0][0] if pools else "",
                "dominant_negative_subtype": subtypes.most_common(1)[0][0] if subtypes.get("", 0) < len(grp) else "",
            }
        )
    return pd.DataFrame(rows).sort_values(["binary_label", "group_size", "leakage_group_id"], ascending=[True, False, True])


def group_size_distribution(groups: pd.DataFrame, binary_label: str) -> pd.DataFrame:
    subset = groups[groups["binary_label"] == binary_label].copy()
    if subset.empty:
        return pd.DataFrame()
    hist = subset["group_size"].value_counts().sort_index().reset_index()
    hist.columns = ["group_size", "group_count"]
    hist["binary_label"] = binary_label
    hist["cumulative_groups"] = hist["group_count"].cumsum()
    hist["cumulative_records"] = (hist["group_size"] * hist["group_count"]).cumsum()
    return hist


def assign_groups_greedy(
    groups: pd.DataFrame,
    targets: SplitTargets,
    seed: int,
) -> dict[str, str]:
    """Assign each leakage group atomically to TRAIN/VALIDATION/TEST."""
    total_records = int(groups["group_size"].sum())
    total_pos = int(groups.loc[groups["binary_label"] == BINARY_POSITIVE, "group_size"].sum())
    total_neg = total_records - total_pos

    target_records = {
        "TRAIN": targets.train * total_records,
        "VALIDATION": targets.validation * total_records,
        "TEST": targets.test * total_records,
    }
    target_pos = {
        "TRAIN": targets.train * total_pos,
        "VALIDATION": targets.validation * total_pos,
        "TEST": targets.test * total_pos,
    }
    target_neg = {
        "TRAIN": targets.train * total_neg,
        "VALIDATION": targets.validation * total_neg,
        "TEST": targets.test * total_neg,
    }

    ordered = groups.copy()
    ordered["_order"] = ordered["leakage_group_id"].map(lambda g: _group_order_key(str(g), seed))
    ordered = ordered.sort_values(["_order", "group_size", "leakage_group_id"], ascending=[True, False, True])

    state = {
        p: {"records": 0, "pos": 0, "neg": 0, "groups": 0}
        for p in PARTITIONS
    }
    assignment: dict[str, str] = {}

    for _, row in ordered.iterrows():
        gid = str(row["leakage_group_id"])
        size = int(row["group_size"])
        is_pos = row["binary_label"] == BINARY_POSITIVE

        best_part = PARTITIONS[0]
        best_cost = float("inf")
        for part in PARTITIONS:
            trial = {k: dict(v) for k, v in state.items()}
            trial[part]["records"] += size
            trial[part]["groups"] += 1
            if is_pos:
                trial[part]["pos"] += size
            else:
                trial[part]["neg"] += size

            cost = 0.0
            for p in PARTITIONS:
                cost += ((trial[p]["records"] - target_records[p]) / total_records) ** 2
                cost += 0.5 * ((trial[p]["pos"] - target_pos[p]) / max(total_pos, 1)) ** 2
                cost += 0.5 * ((trial[p]["neg"] - target_neg[p]) / max(total_neg, 1)) ** 2
            if cost < best_cost:
                best_cost = cost
                best_part = part

        assignment[gid] = best_part
        state[best_part]["records"] += size
        state[best_part]["groups"] += 1
        if is_pos:
            state[best_part]["pos"] += size
        else:
            state[best_part]["neg"] += size

    return assignment


def verify_assignment_integrity(corpus: pd.DataFrame, assignment: dict[str, str]) -> dict[str, Any]:
    violations = 0
    for gid, parts in corpus.groupby("leakage_group_id")["source_record_id"].count().items():
        _ = parts  # noqa: F841
    mapped = corpus.copy()
    mapped["partition"] = mapped["leakage_group_id"].map(assignment)
    if mapped["partition"].isna().any():
        violations += int(mapped["partition"].isna().sum())

    cross = (
        mapped.groupby("leakage_group_id")["partition"].nunique().gt(1).sum()
    )
    violations += int(cross)

    return {
        "leakage_integrity_pass": violations == 0 and cross == 0,
        "unassigned_records": int(mapped["partition"].isna().sum()),
        "split_groups": int(cross),
    }


def partition_metrics(
    corpus: pd.DataFrame,
    assignment: dict[str, str],
    targets: SplitTargets,
) -> dict[str, Any]:
    df = corpus.copy()
    df["partition"] = df["leakage_group_id"].map(assignment)
    total = len(df)
    total_pos = int((df["binary_label"] == BINARY_POSITIVE).sum())

    metrics: dict[str, Any] = {
        "strategy": targets.name,
        "target_train_pct": targets.train,
        "target_validation_pct": targets.validation,
        "target_test_pct": targets.test,
    }

    for part in PARTITIONS:
        sub = df[df["partition"] == part]
        pos = int((sub["binary_label"] == BINARY_POSITIVE).sum())
        neg = int((sub["binary_label"] == BINARY_NEGATIVE).sum())
        n = len(sub)
        pos_groups = sub[sub["binary_label"] == BINARY_POSITIVE]["leakage_group_id"].nunique()
        neg_groups = sub[sub["binary_label"] == BINARY_NEGATIVE]["leakage_group_id"].nunique()
        metrics[f"{part.lower()}_records"] = n
        metrics[f"{part.lower()}_pct"] = round(n / total, 6)
        metrics[f"{part.lower()}_phishing"] = pos
        metrics[f"{part.lower()}_non_phishing"] = neg
        metrics[f"{part.lower()}_pn_ratio"] = round(neg / pos, 4) if pos else None
        metrics[f"{part.lower()}_positive_groups"] = int(pos_groups)
        metrics[f"{part.lower()}_negative_groups"] = int(neg_groups)

    metrics["train_pct_deviation"] = round(abs(metrics["train_pct"] - targets.train), 6)
    metrics["validation_pct_deviation"] = round(abs(metrics["validation_pct"] - targets.validation), 6)
    metrics["test_pct_deviation"] = round(abs(metrics["test_pct"] - targets.test), 6)
    metrics["total_pct_deviation"] = (
        metrics["train_pct_deviation"]
        + metrics["validation_pct_deviation"]
        + metrics["test_pct_deviation"]
    )
    metrics["validation_phishing_pct_of_total_pos"] = round(
        metrics["validation_phishing"] / total_pos, 6
    )
    metrics["test_phishing_pct_of_total_pos"] = round(metrics["test_phishing"] / total_pos, 6)
    return metrics


def composition_tables(corpus: pd.DataFrame, assignment: dict[str, str]) -> dict[str, pd.DataFrame]:
    df = corpus.copy()
    df["partition"] = df["leakage_group_id"].map(assignment)

    source_rows = []
    for part in PARTITIONS:
        sub = df[df["partition"] == part]
        for source, count in sub["source_dataset"].value_counts().items():
            source_rows.append(
                {
                    "partition": part,
                    "source_dataset": source,
                    "record_count": int(count),
                    "partition_pct": round(count / len(sub), 6) if len(sub) else 0.0,
                }
            )
    subtype_rows = []
    for part in PARTITIONS:
        sub = df[df["partition"] == part]
        neg = sub[sub["binary_label"] == BINARY_NEGATIVE]
        for st, count in neg["negative_subtype"].value_counts().items():
            subtype_rows.append(
                {
                    "partition": part,
                    "negative_subtype": st,
                    "record_count": int(count),
                    "partition_pct_of_negatives": round(count / len(neg), 6) if len(neg) else 0.0,
                }
            )
    pool_rows = []
    for part in PARTITIONS:
        sub = df[df["partition"] == part]
        pos = sub[sub["binary_label"] == BINARY_POSITIVE]
        for pool, count in pos["positive_pool"].value_counts().items():
            pool_rows.append(
                {
                    "partition": part,
                    "positive_pool": pool,
                    "record_count": int(count),
                    "partition_pct_of_positives": round(count / len(pos), 6) if len(pos) else 0.0,
                }
            )

    return {
        "source": pd.DataFrame(source_rows),
        "subtype": pd.DataFrame(subtype_rows),
        "positive_pool": pd.DataFrame(pool_rows),
    }


def large_group_diagnostics(
    corpus: pd.DataFrame,
    groups: pd.DataFrame,
    assignment: dict[str, str],
    strategy: str,
    seed: int,
) -> pd.DataFrame:
    top = groups.nlargest(20, "group_size")
    rows = []
    for _, g in top.iterrows():
        gid = g["leakage_group_id"]
        part = assignment[gid]
        rows.append(
            {
                "strategy": strategy,
                "seed": seed,
                "leakage_group_id": gid,
                "binary_label": g["binary_label"],
                "group_size": int(g["group_size"]),
                "partition": part,
                "dominant_source": g["dominant_source"],
                "dominant_positive_pool": g.get("dominant_positive_pool", ""),
                "dominant_negative_subtype": g.get("dominant_negative_subtype", ""),
            }
        )
    return pd.DataFrame(rows)


def evaluate_all_candidates(
    corpus: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    seeds: list[int] | None = None,
    strategies: list[tuple[str, float, float, float]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], dict[str, str]]]:
    seeds = seeds or DEFAULT_SEEDS
    strategies = strategies or DEFAULT_STRATEGIES
    eval_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    assignments: dict[tuple[str, int], dict[str, str]] = {}

    for name, tr, va, te in strategies:
        targets = SplitTargets(name=name, train=tr, validation=va, test=te)
        seed_metrics: list[dict[str, Any]] = []
        for seed in seeds:
            assignment = assign_groups_greedy(groups, targets, seed)
            integrity = verify_assignment_integrity(corpus, assignment)
            if not integrity["leakage_integrity_pass"]:
                raise PartitionDesignError(f"Leakage violation: {name} seed={seed}")
            metrics = partition_metrics(corpus, assignment, targets)
            metrics["seed"] = seed
            metrics.update(integrity)
            eval_rows.append(metrics)
            seed_metrics.append(metrics)
            assignments[(name, seed)] = assignment

        for part in PARTITIONS:
            key = f"{part.lower()}_records" if part != "VALIDATION" else "validation_records"
            vals = [m[key] for m in seed_metrics]
            pos_key = f"{part.lower()}_phishing" if part != "VALIDATION" else "validation_phishing"
            pos_vals = [m[pos_key] for m in seed_metrics]
            stability_rows.append(
                {
                    "strategy": name,
                    "partition": part,
                    "record_count_mean": round(float(np.mean(vals)), 2),
                    "record_count_min": int(min(vals)),
                    "record_count_max": int(max(vals)),
                    "record_count_std": round(float(np.std(vals)), 4),
                    "phishing_count_mean": round(float(np.mean(pos_vals)), 2),
                    "phishing_count_min": int(min(pos_vals)),
                    "phishing_count_max": int(max(pos_vals)),
                    "phishing_count_std": round(float(np.std(pos_vals)), 4),
                }
            )

    return pd.DataFrame(eval_rows), pd.DataFrame(stability_rows), assignments


def select_recommended_strategy(eval_df: pd.DataFrame, stability_df: pd.DataFrame) -> dict[str, Any]:
    """Select strategy using transparent multi-criteria comparison."""
    strategy_scores: list[dict[str, Any]] = []
    for strategy in eval_df["strategy"].unique():
        sub = eval_df[eval_df["strategy"] == strategy]
        seed42 = sub[sub["seed"] == 42]
        if seed42.empty:
            seed42 = sub.iloc[[0]]
        row = seed42.iloc[0]
        stab = stability_df[stability_df["strategy"] == strategy]
        pos_std = float(stab["phishing_count_std"].mean())
        rec_std = float(stab["record_count_std"].mean())

        # Prefer: low pct deviation, adequate val/test positives (>=100 each as soft floor), stable seeds
        val_pos = int(row["validation_phishing"])
        test_pos = int(row["test_phishing"])
        eval_adequacy = min(val_pos, test_pos)
        score = {
            "strategy": strategy,
            "total_pct_deviation": float(row["total_pct_deviation"]),
            "validation_phishing": val_pos,
            "test_phishing": test_pos,
            "train_phishing": int(row["train_phishing"]),
            "min_eval_phishing": eval_adequacy,
            "mean_phishing_count_std": pos_std,
            "mean_record_count_std": rec_std,
            "validation_pct_deviation": float(row["validation_pct_deviation"]),
            "test_pct_deviation": float(row["test_pct_deviation"]),
        }
        strategy_scores.append(score)

    scores_df = pd.DataFrame(strategy_scores)
    # Rank: higher min_eval_phishing, lower deviation, lower stability std
    scores_df["rank_key"] = (
        -scores_df["min_eval_phishing"] * 1000
        + scores_df["total_pct_deviation"] * 100
        + scores_df["mean_phishing_count_std"] * 10
    )
    scores_df = scores_df.sort_values("rank_key")
    best = scores_df.iloc[0]

    insufficient = best["min_eval_phishing"] < 80
    status = (
        "PARTITION_STRATEGY_REVIEW_REQUIRED"
        if insufficient
        else "PARTITION_DESIGN_COMPLETE_FREEZE_PENDING"
    )

    return {
        "recommended_strategy": str(best["strategy"]),
        "recommended_seed": 42,
        "selection_status": status,
        "selection_rationale": (
            f"Strategy {best['strategy']} selected because it balances target-size deviation "
            f"(total deviation={best['total_pct_deviation']:.4f}), evaluation-positive counts "
            f"(validation={best['validation_phishing']}, test={best['test_phishing']}), and "
            f"seed stability (mean phishing count std={best['mean_phishing_count_std']:.4f}) "
            f"relative to alternatives. Larger validation/test fractions improve positive evaluation "
            f"reliability at the cost of fewer training positives."
        ),
        "strategy_comparison": scores_df.drop(columns=["rank_key"]).to_dict(orient="records"),
        "review_required": bool(insufficient),
    }


def write_source_shortcut_analysis(project_root: Path) -> None:
    content = """# Source-Shortcut Analysis — Email Corpus v1 Partition Design

## Core limitation

Email Corpus v1 exhibits strong source/class association:

| Class | Dominant sources |
|-------|------------------|
| PHISHING | Nazario, PhishFuzzer |
| NON_PHISHING | CEAS-08, Enron, SpamAssassin, Ling |

## Question 1: Can the main split be leakage-safe and source-independent?

**No.** Leakage-safe splitting operates on `leakage_group_id` and preserves source composition
within each class. Ordinary stratified train/validation/test assignment cannot remove source shortcut
risk while also preserving template/leakage integrity.

## Question 2: Source presence by class

Every positive record originates from Nazario or PhishFuzzer. Every negative record originates
from CEAS-08, Enron, SpamAssassin, or Ling. There is no within-corpus source that appears in both
binary classes.

## Question 3: Source-held-out evaluation without changing class composition?

Holding out an entire negative source (e.g. CEAS-08) removes a large fraction of NON_PHISHING
records and changes class composition unless the held-out set is used only for external evaluation,
not as part of the main three-way split.

Holding out Nazario for positives would remove 1,437 of 1,493 PHISHING records (96.2%), leaving
only 56 supplementary PhishFuzzer positives for training. This is not viable as the primary
training partition.

## Question 4: Nazario held-out feasibility

Not supported as the main partition design. Nazario constitutes the REAL_PHISHING_POOL and the
majority of phishing supervision.

## Question 5: PhishFuzzer held-out feasibility

PhishFuzzer contributes only 56 supplementary positives. A PhishFuzzer-held-out evaluation could
test supplementary-pool generalization, but it is too small to serve as the primary test set for
phishing detection performance.

## Question 6: Reasonable future source-generalization evaluation

A future **source-robustness protocol** (separate from the main frozen split) could include:

1. **Nazario-train / PhishFuzzer-eval** probe within TRAIN-only experiments (not replacing TEST)
2. **Negative source-held-out** evaluation on CEAS-08 or Enron as an external NON_PHISHING stress test
3. **HOLDOUT_OOD** Nigerian Fraud for out-of-distribution robustness (already excluded from Corpus v1)

These are evaluation protocols, not reasons to redesign Corpus v1 membership or break leakage groups.

## Implication for Notebook 04

The recommended partition optimizes leakage integrity, class representation, and evaluation-positive
counts. Source shortcut risk must be addressed transparently in model evaluation and interpretation,
not by artificial source balancing during partition design.
"""
    (project_root / REPORT_DIR_REL / "source_shortcut_analysis.md").write_text(content, encoding="utf-8")


def write_methodology(project_root: Path, summary: dict[str, Any]) -> None:
    rec = summary["recommendation"]
    content = f"""# Email Corpus v1 — Partition Design Methodology

**Design version:** `{PARTITION_DESIGN_VERSION}`  
**Status:** {rec['selection_status']}

## Objective

Design a leakage-safe, reproducible train/validation/test partition strategy for frozen Email Corpus v1.
This stage does **not** freeze final split CSVs or perform class balancing.

## Atomic unit

`leakage_group_id` — all members of a group must remain in the same partition.

## Candidate strategies evaluated

{json.dumps(summary['strategies_evaluated'], indent=2)}

## Seeds evaluated

{summary['seeds_evaluated']}

## Recommendation

| Field | Value |
|-------|-------|
| Strategy | `{rec['recommended_strategy']}` |
| Seed | {rec['recommended_seed']} |
| Status | `{rec['selection_status']}` |

{rec['selection_rationale']}

## Test-set governance (future freeze)

- **TEST:** untouched final evaluation; no tuning or model selection
- **VALIDATION:** hyperparameters, thresholds, model selection
- **TRAIN:** fitting; future class-ratio and positive-sufficiency experiments operate here only

## Corpus integrity

Input SHA-256: `{summary['corpus_verification_before']['sha256']}`  
Post-analysis SHA-256: `{summary['corpus_verification_after']['sha256']}`
"""
    (project_root / REPORT_DIR_REL / "partition_design_methodology.md").write_text(content, encoding="utf-8")


def run_partition_design(project_root: Path, *, write_outputs: bool = True) -> dict[str, Any]:
    corpus = load_frozen_corpus(project_root)
    verify_before = verify_corpus_v1(project_root, corpus)

    groups = build_leakage_group_summary(corpus)
    pos_dist = group_size_distribution(groups, BINARY_POSITIVE)
    neg_dist = group_size_distribution(groups, BINARY_NEGATIVE)

    eval_df, stability_df, all_assignments = evaluate_all_candidates(corpus, groups)
    recommendation = select_recommended_strategy(eval_df, stability_df)

    rec_key = (recommendation["recommended_strategy"], recommendation["recommended_seed"])
    rec_assignment = all_assignments[rec_key]
    comps = composition_tables(corpus, rec_assignment)
    large_diag = large_group_diagnostics(
        corpus,
        groups,
        rec_assignment,
        recommendation["recommended_strategy"],
        recommendation["recommended_seed"],
    )

    proposed = corpus[
        [
            "source_record_id",
            "binary_label",
            "leakage_group_id",
            "leakage_group_size",
            "source_dataset",
            "positive_pool",
            "negative_subtype",
        ]
    ].copy()
    proposed["partition_proposed"] = proposed["leakage_group_id"].map(rec_assignment)
    proposed["partition_design_version"] = PARTITION_DESIGN_VERSION
    proposed["partition_strategy"] = recommendation["recommended_strategy"]
    proposed["partition_seed"] = recommendation["recommended_seed"]
    proposed["assignment_status"] = "PROPOSED_NOT_FROZEN"
    proposed = proposed.sort_values("source_record_id").reset_index(drop=True)

    verify_after = verify_corpus_v1(project_root, load_frozen_corpus(project_root))

    summary: dict[str, Any] = {
        "partition_design_version": PARTITION_DESIGN_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_verification_before": verify_before,
        "corpus_verification_after": verify_after,
        "corpus_unchanged": verify_before["sha256"] == verify_after["sha256"],
        "strategies_evaluated": [s[0] for s in DEFAULT_STRATEGIES],
        "seeds_evaluated": DEFAULT_SEEDS,
        "recommendation": recommendation,
        "final_status": recommendation["selection_status"],
        "seed42_metrics_by_strategy": eval_df[eval_df["seed"] == 42].to_dict(orient="records"),
        "test_set_governance": {
            "TEST": "Untouched final evaluation only",
            "VALIDATION": "Model/threshold selection",
            "TRAIN": "Fitting; class-ratio and positive-sufficiency experiments restricted to TRAIN",
        },
        "future_experiments_documented": [
            "Class-ratio experiments: TRAIN only",
            "Positive-data sufficiency: vary TRAIN positives only; fixed VAL/TEST",
        ],
        "known_limitations": [
            "Source-shortcut risk cannot be removed by leakage-safe splitting alone",
            "Exact target percentages unattainable due to discrete group sizes",
            "Proposed assignment is not a frozen split artifact",
        ],
    }

    if write_outputs:
        report_dir = project_root / REPORT_DIR_REL
        report_dir.mkdir(parents=True, exist_ok=True)

        write_methodology(project_root, summary)
        write_source_shortcut_analysis(project_root)

        groups.to_csv(report_dir / "corpus_group_summary.csv", index=False)
        groups[groups["binary_label"] == BINARY_POSITIVE].to_csv(
            report_dir / "positive_group_distribution.csv", index=False
        )
        groups[groups["binary_label"] == BINARY_NEGATIVE].to_csv(
            report_dir / "negative_group_distribution.csv", index=False
        )
        pd.concat([pos_dist, neg_dist], ignore_index=True).to_csv(
            report_dir / "leakage_group_distribution.csv", index=False
        )
        eval_df.to_csv(report_dir / "candidate_partition_evaluation.csv", index=False)
        stability_df.to_csv(report_dir / "seed_stability_analysis.csv", index=False)
        comps["source"].to_csv(report_dir / "partition_source_composition.csv", index=False)
        comps["subtype"].to_csv(report_dir / "partition_subtype_composition.csv", index=False)
        comps["positive_pool"].to_csv(
            report_dir / "partition_positive_pool_composition.csv", index=False
        )
        large_diag.to_csv(report_dir / "large_group_partition_diagnostics.csv", index=False)
        proposed.to_csv(report_dir / "proposed_partition_assignment.csv", index=False)

        with (report_dir / "partition_design_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=True, default=str)

    return summary
