"""EXP05 — Training-ratio confirmation and training-subset policy selection."""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from email_pipeline.experiments.exp04_training_ratio import (
    BINARY_NEGATIVE,
    BINARY_POSITIVE,
    DEFAULT_SAMPLING_SEEDS,
    LOGISTIC_REGRESSION_CONFIG,
    TFIDF_CONFIG,
    TRAIN_NEGATIVE,
    TRAIN_POSITIVE,
    TRAIN_REL,
    VALIDATION_REL,
    TEST_REL,
    aggregate_metrics,
    build_negative_group_table,
    compute_metrics,
    composition_rows,
    prepare_text,
    sample_nested_negative_groups,
    verify_frozen_inputs,
    _stratum_order,
)
from email_pipeline.preprocessing import sha256_file

EXPERIMENT_ID = "EXP_EMAIL_05"
EXPERIMENT_NAME = "TRAINING_RATIO_CONFIRMATION"
EXPERIMENT_VERSION = "exp05_training_ratio_confirmation_v1"
REPORT_DIR_REL = "reports/email_training/experiments/exp05_training_ratio_confirmation"
FIGURES_DIR_REL = f"{REPORT_DIR_REL}/figures"

PRIMARY_THRESHOLD = 0.5
THRESHOLD_SENSITIVITY_GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

RATIO_CONFIGS: list[dict[str, Any]] = [
    {"ratio_name": "1_4", "target_negatives": TRAIN_POSITIVE * 4, "target_ratio_label": "1:4"},
    {"ratio_name": "1_5", "target_negatives": TRAIN_POSITIVE * 5, "target_ratio_label": "1:5"},
    {"ratio_name": "1_6", "target_negatives": TRAIN_POSITIVE * 6, "target_ratio_label": "1:6"},
    {"ratio_name": "1_7", "target_negatives": TRAIN_POSITIVE * 7, "target_ratio_label": "1:7"},
    {"ratio_name": "1_8", "target_negatives": TRAIN_POSITIVE * 8, "target_ratio_label": "1:8"},
    {"ratio_name": "1_9", "target_negatives": TRAIN_POSITIVE * 9, "target_ratio_label": "1:9"},
    {"ratio_name": "1_10", "target_negatives": TRAIN_POSITIVE * 10, "target_ratio_label": "1:10"},
    {"ratio_name": "1_12", "target_negatives": TRAIN_POSITIVE * 12, "target_ratio_label": "1:12"},
    {
        "ratio_name": "NATURAL",
        "target_negatives": TRAIN_NEGATIVE,
        "target_ratio_label": "~1:42.27",
    },
]

NATURAL_SOURCE_BASELINE: dict[str, float] | None = None


def preregistered_selection_policy() -> dict[str, Any]:
    """Selection criteria fixed before EXP05 outcome inspection."""
    return {
        "policy_version": "exp05_ratio_selection_v1",
        "primary_requirements": {
            "min_mean_phishing_recall": 0.90,
            "max_mean_fp_per_1000_legitimate": 1.0,
            "min_mean_phishing_precision": 0.95,
            "max_phishing_recall_std": 0.03,
            "max_phishing_f1_std": 0.03,
            "require_all_negative_sources_present": True,
            "require_ham_and_spam_present": True,
            "require_whole_leakage_groups": True,
        },
        "diversity_requirements": {
            "max_source_proportion_deviation_pp": 3.0,
            "max_subtype_proportion_deviation_pp": 3.0,
        },
        "secondary_objectives_order": [
            "higher_phishing_f1_mean",
            "higher_pr_auc_mean",
            "lower_false_positives_mean",
            "lower_false_negatives_mean",
            "lower_source_deviation",
            "lower_computational_cost",
        ],
        "parsimony_rule": {
            "practically_equivalent_f1_abs_diff": 0.005,
            "practically_equivalent_pr_auc_abs_diff": 0.003,
            "prefer_smaller_training_set_when_equivalent": True,
        },
        "analysis_thresholds": {
            "primary_fixed_threshold": PRIMARY_THRESHOLD,
            "sensitivity_threshold_grid": THRESHOLD_SENSITIVITY_GRID,
            "sensitivity_is_diagnostic_only": True,
        },
        "outcome_labels": {
            "single_ratio_selected": "TRAINING_RATIO_SELECTED",
            "region_retained": "TRAINING_RATIO_REGION_RETAINED",
            "inconclusive": "TRAINING_RATIO_INCONCLUSIVE",
        },
        "note": (
            "Policy registered before EXP05 metric inspection. NATURAL is reference-only "
            "and must not win automatically on PR-AUC alone."
        ),
    }


def build_nested_samples_for_seed(groups: pd.DataFrame, seed: int) -> dict[str, set[str]]:
    order = _stratum_order(groups, seed)
    samples: dict[str, set[str]] = {}
    previous: set[str] | None = None
    for cfg in RATIO_CONFIGS:
        selected, order = sample_nested_negative_groups(
            groups,
            cfg["target_negatives"],
            seed=seed,
            previous_groups=previous,
            group_order=order,
        )
        samples[cfg["ratio_name"]] = selected
        previous = selected
    return samples


def verify_nested_membership(samples: dict[str, set[str]]) -> dict[str, Any]:
    ordered = [c["ratio_name"] for c in RATIO_CONFIGS if c["ratio_name"] != "NATURAL"]
    violations: list[str] = []
    for i in range(len(ordered) - 1):
        smaller = ordered[i]
        larger = ordered[i + 1]
        if not samples[smaller].issubset(samples[larger]):
            violations.append(f"{smaller} not subset of {larger}")
    return {"nested_verified": len(violations) == 0, "violations": violations}


def natural_source_subtype_baseline(negatives: pd.DataFrame) -> dict[str, Any]:
    total = len(negatives)
    source_pcts = {
        str(k): round(v / total, 6) for k, v in negatives["source_dataset"].value_counts().items()
    }
    subtype_pcts = {
        str(k): round(v / total, 6) for k, v in negatives["negative_subtype"].value_counts().items()
    }
    return {"source_pcts": source_pcts, "subtype_pcts": subtype_pcts}


def diversity_diagnostics(
    negatives: pd.DataFrame,
    selected_groups: set[str],
    *,
    ratio_name: str,
    seed: int,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    sub = negatives[negatives["leakage_group_id"].astype(str).isin(selected_groups)]
    actual_neg = len(sub)
    row: dict[str, Any] = {
        "ratio_name": ratio_name,
        "seed": seed,
        "actual_negatives": actual_neg,
        "negative_leakage_groups": int(sub["leakage_group_id"].nunique()),
    }
    group_sizes = sub.groupby("leakage_group_id").size()
    row["singleton_groups"] = int((group_sizes == 1).sum())
    row["groups_ge_10"] = int((group_sizes >= 10).sum())
    row["max_group_size"] = int(group_sizes.max()) if len(group_sizes) else 0

    sources_present = set(sub["source_dataset"].astype(str).unique())
    subtypes_present = set(sub["negative_subtype"].astype(str).unique())
    row["all_sources_present"] = sources_present >= set(baseline["source_pcts"].keys())
    row["ham_present"] = "HAM" in subtypes_present
    row["spam_present"] = "SPAM" in subtypes_present

    max_source_dev = 0.0
    max_subtype_dev = 0.0
    if actual_neg:
        for source, natural_pct in baseline["source_pcts"].items():
            actual_pct = (sub["source_dataset"] == source).mean()
            dev_pp = abs(actual_pct - natural_pct) * 100
            row[f"source_{source}_dev_pp"] = round(dev_pp, 4)
            max_source_dev = max(max_source_dev, dev_pp)
        for subtype, natural_pct in baseline["subtype_pcts"].items():
            actual_pct = (sub["negative_subtype"] == subtype).mean()
            dev_pp = abs(actual_pct - natural_pct) * 100
            row[f"subtype_{subtype}_dev_pp"] = round(dev_pp, 4)
            max_subtype_dev = max(max_subtype_dev, dev_pp)

    row["max_source_proportion_deviation_pp"] = round(max_source_dev, 4)
    row["max_subtype_proportion_deviation_pp"] = round(max_subtype_dev, 4)
    row["unique_combined_text_approx"] = int(sub.assign(
        t=sub["subject_original"].fillna("") + "\n" + sub["body_original"].fillna("")
    )["t"].nunique())
    return row


def train_evaluate_with_probs(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    validation: pd.DataFrame,
    selected_groups: set[str],
    *,
    ratio_name: str,
    seed: int,
    threshold: float = PRIMARY_THRESHOLD,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray]:
    neg_sample = negatives[negatives["leakage_group_id"].astype(str).isin(selected_groups)]
    train_df = pd.concat([positives, neg_sample], ignore_index=True)
    train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    x_train = prepare_text(train_df)
    x_val = prepare_text(validation)
    y_train = (train_df["binary_label"] == BINARY_POSITIVE).astype(int).to_numpy()
    y_val = (validation["binary_label"] == BINARY_POSITIVE).astype(int).to_numpy()

    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(**TFIDF_CONFIG)
    x_train_mat = vectorizer.fit_transform(x_train)
    vectorize_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    x_val_mat = vectorizer.transform(x_val)
    transform_val_time = time.perf_counter() - t1

    t2 = time.perf_counter()
    clf = LogisticRegression(**LOGISTIC_REGRESSION_CONFIG)
    clf.fit(x_train_mat, y_train)
    train_time = time.perf_counter() - t2

    t3 = time.perf_counter()
    y_prob = clf.predict_proba(x_val_mat)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    infer_time = time.perf_counter() - t3

    metrics = compute_metrics(y_val, y_pred, y_prob)
    metrics.update(
        {
            "ratio_name": ratio_name,
            "seed": seed,
            "training_rows": int(len(train_df)),
            "training_negatives": int(len(neg_sample)),
            "training_phishing": TRAIN_POSITIVE,
            "tfidf_vocabulary_size": int(len(vectorizer.vocabulary_)),
            "sparse_train_shape": [int(x_train_mat.shape[0]), int(x_train_mat.shape[1])],
            "sparse_val_shape": [int(x_val_mat.shape[0]), int(x_val_mat.shape[1])],
            "vectorize_time_sec": round(vectorize_time, 4),
            "validation_transform_time_sec": round(transform_val_time, 4),
            "train_time_sec": round(train_time, 4),
            "validation_inference_time_sec": round(infer_time, 4),
            "decision_threshold": threshold,
            "analysis_type": "PRIMARY" if threshold == PRIMARY_THRESHOLD else "SENSITIVITY",
        }
    )

    neg_diag = negative_source_error_analysis(validation, y_pred, y_val)
    pos_diag = positive_pool_error_analysis(validation, y_pred, y_val)
    for row in neg_diag:
        row["ratio_name"] = ratio_name
        row["seed"] = seed
        row["decision_threshold"] = threshold
    for row in pos_diag:
        row["ratio_name"] = ratio_name
        row["seed"] = seed
        row["decision_threshold"] = threshold

    return metrics, neg_diag, pos_diag, y_prob, y_val


def negative_source_error_analysis(
    validation: pd.DataFrame, y_pred: np.ndarray, y_true: np.ndarray
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    val = validation.copy()
    val["y_true"] = y_true
    val["y_pred"] = y_pred
    neg = val[val["y_true"] == 0]
    for source, sub in neg.groupby("source_dataset"):
        fp = int(((sub["y_pred"] == 1)).sum())
        n = len(sub)
        rows.append(
            {
                "source_dataset": source,
                "validation_negative_records": n,
                "false_positives": fp,
                "fp_rate": round(fp / n, 6) if n else None,
                "fp_per_1000": round(1000 * fp / n, 4) if n else None,
            }
        )
    return rows


def positive_pool_error_analysis(
    validation: pd.DataFrame, y_pred: np.ndarray, y_true: np.ndarray
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    val = validation.copy()
    val["y_true"] = y_true
    val["y_pred"] = y_pred
    pos = val[val["y_true"] == 1]
    for pool, sub in pos.groupby(pos["positive_pool"].fillna("REAL_PHISHING_POOL")):
        fn = int((sub["y_pred"] == 0).sum())
        rows.append(
            {
                "positive_pool": str(pool),
                "validation_positive_records": len(sub),
                "false_negatives": fn,
                "fn_rate": round(fn / len(sub), 6) if len(sub) else None,
            }
        )
    return rows


def threshold_sensitivity_from_probs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    ratio_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for threshold in THRESHOLD_SENSITIVITY_GRID:
        y_pred = (y_prob >= threshold).astype(int)
        metrics = compute_metrics(y_true, y_pred, y_prob)
        rows.append(
            {
                "ratio_name": ratio_name,
                "seed": seed,
                "decision_threshold": threshold,
                **metrics,
            }
        )
    return rows


def diminishing_returns_analysis(
    aggregate_df: pd.DataFrame, composition_df: pd.DataFrame, cost_df: pd.DataFrame
) -> pd.DataFrame:
    order = [c["ratio_name"] for c in RATIO_CONFIGS]
    agg = aggregate_df.set_index("ratio_name").loc[order].reset_index()
    comp = composition_df[composition_df["seed"] == 42].set_index("ratio_name").loc[order].reset_index()
    cost = cost_df.groupby("ratio_name")["training_rows"].mean().reindex(order)

    rows: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    for _, arow in agg.iterrows():
        rn = arow["ratio_name"]
        crow = comp.loc[comp["ratio_name"] == rn].iloc[0]
        row = {
            "ratio_name": rn,
            "actual_negatives": int(crow["actual_negatives"]),
            "phishing_precision_mean": arow["phishing_precision_mean"],
            "phishing_recall_mean": arow["phishing_recall_mean"],
            "phishing_f1_mean": arow["phishing_f1_mean"],
            "pr_auc_mean": arow["pr_auc_mean"],
            "false_positives_mean": arow["false_positives_mean"],
            "false_negatives_mean": arow["false_negatives_mean"],
            "mean_training_rows": round(float(cost.loc[rn]), 2),
        }
        if prev is not None:
            row["delta_negatives"] = row["actual_negatives"] - prev["actual_negatives"]
            row["delta_precision"] = round(row["phishing_precision_mean"] - prev["phishing_precision_mean"], 6)
            row["delta_recall"] = round(row["phishing_recall_mean"] - prev["phishing_recall_mean"], 6)
            row["delta_f1"] = round(row["phishing_f1_mean"] - prev["phishing_f1_mean"], 6)
            row["delta_pr_auc"] = round(row["pr_auc_mean"] - prev["pr_auc_mean"], 6)
            row["delta_fp"] = round(row["false_positives_mean"] - prev["false_positives_mean"], 6)
            row["delta_fn"] = round(row["false_negatives_mean"] - prev["false_negatives_mean"], 6)
            row["delta_training_rows"] = round(row["mean_training_rows"] - prev["mean_training_rows"], 2)
        rows.append(row)
        prev = row
    return pd.DataFrame(rows)


def apply_selection_policy(
    aggregate_df: pd.DataFrame,
    diversity_df: pd.DataFrame,
    cost_df: pd.DataFrame,
    policy: dict[str, Any],
) -> dict[str, Any]:
    pri = policy["primary_requirements"]
    div = policy["diversity_requirements"]
    parsimony = policy["parsimony_rule"]

    diversity_agg = (
        diversity_df.groupby("ratio_name")
        .agg(
            all_sources_present=("all_sources_present", "all"),
            ham_present=("ham_present", "all"),
            spam_present=("spam_present", "all"),
            max_source_dev_pp=("max_source_proportion_deviation_pp", "max"),
            max_subtype_dev_pp=("max_subtype_proportion_deviation_pp", "max"),
            mean_actual_negatives=("actual_negatives", "mean"),
        )
        .reset_index()
    )
    merged = aggregate_df.merge(diversity_agg, on="ratio_name", how="left")
    cost_mean = cost_df.groupby("ratio_name")["training_rows"].mean().reset_index(name="mean_training_rows")
    merged = merged.merge(cost_mean, on="ratio_name", how="left")

    passing = merged[
        (merged["phishing_recall_mean"] >= pri["min_mean_phishing_recall"])
        & (merged["fp_per_1000_legitimate_mean"] <= pri["max_mean_fp_per_1000_legitimate"])
        & (merged["phishing_precision_mean"] >= pri["min_mean_phishing_precision"])
        & (merged["phishing_recall_std"] <= pri["max_phishing_recall_std"])
        & (merged["phishing_f1_std"] <= pri["max_phishing_f1_std"])
        & (merged["all_sources_present"])
        & (merged["ham_present"])
        & (merged["spam_present"])
        & (merged["max_source_dev_pp"] <= div["max_source_proportion_deviation_pp"])
        & (merged["max_subtype_dev_pp"] <= div["max_subtype_proportion_deviation_pp"])
    ].copy()

    requirement_audit = []
    for _, row in merged.iterrows():
        requirement_audit.append(
            {
                "ratio_name": row["ratio_name"],
                "passes_recall": bool(row["phishing_recall_mean"] >= pri["min_mean_phishing_recall"]),
                "passes_fp_per_1000": bool(
                    row["fp_per_1000_legitimate_mean"] <= pri["max_mean_fp_per_1000_legitimate"]
                ),
                "passes_precision": bool(row["phishing_precision_mean"] >= pri["min_mean_phishing_precision"]),
                "passes_recall_std": bool(row["phishing_recall_std"] <= pri["max_phishing_recall_std"]),
                "passes_f1_std": bool(row["phishing_f1_std"] <= pri["max_phishing_f1_std"]),
                "passes_sources": bool(row["all_sources_present"]),
                "passes_ham_spam": bool(row["ham_present"] and row["spam_present"]),
                "passes_source_dev": bool(row["max_source_dev_pp"] <= div["max_source_proportion_deviation_pp"]),
                "passes_subtype_dev": bool(row["max_subtype_dev_pp"] <= div["max_subtype_proportion_deviation_pp"]),
                "passes_all_primary": bool(
                    row["ratio_name"] in set(passing["ratio_name"])
                ),
            }
        )

    if passing.empty:
        return {
            "status": policy["outcome_labels"]["inconclusive"],
            "selected_ratio": None,
            "selected_region": None,
            "passing_ratios": [],
            "requirement_audit": requirement_audit,
            "rationale": "No ratio satisfied all pre-registered primary and diversity requirements.",
            "parsimony_applied": False,
        }

    passing = passing.sort_values(
        ["phishing_f1_mean", "pr_auc_mean", "false_positives_mean", "mean_training_rows"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    selected = passing.iloc[0]
    equivalent = passing[
        (abs(passing["phishing_f1_mean"] - selected["phishing_f1_mean"]) <= parsimony["practically_equivalent_f1_abs_diff"])
        & (
            abs(passing["pr_auc_mean"] - selected["pr_auc_mean"])
            <= parsimony["practically_equivalent_pr_auc_abs_diff"]
        )
    ]
    chosen = equivalent.sort_values("mean_training_rows").iloc[0] if len(equivalent) else selected

    passing_names = passing["ratio_name"].tolist()
    if len(passing_names) == 1:
        status = policy["outcome_labels"]["single_ratio_selected"]
        region = None
        selected_ratio = str(chosen["ratio_name"])
    elif len(equivalent) == 1:
        status = policy["outcome_labels"]["single_ratio_selected"]
        region = None
        selected_ratio = str(chosen["ratio_name"])
    elif len(passing_names) >= 3:
        status = policy["outcome_labels"]["region_retained"]
        region = passing_names
        selected_ratio = None
    else:
        status = policy["outcome_labels"]["single_ratio_selected"]
        region = None
        selected_ratio = str(chosen["ratio_name"])

    if status == policy["outcome_labels"]["region_retained"]:
        return {
            "status": status,
            "selected_ratio": None,
            "selected_region": region,
            "passing_ratios": passing_names,
            "requirement_audit": requirement_audit,
            "rationale": (
                f"Multiple ratios ({', '.join(passing_names)}) satisfy pre-registered requirements; "
                "equivalent performance across the region — retained for project review before subset freeze."
            ),
            "parsimony_applied": False,
        }

    return {
        "status": status,
        "selected_ratio": selected_ratio,
        "selected_region": region,
        "passing_ratios": passing_names,
        "requirement_audit": requirement_audit,
        "chosen_metrics": {
            "phishing_f1_mean": float(chosen["phishing_f1_mean"]),
            "phishing_recall_mean": float(chosen["phishing_recall_mean"]),
            "phishing_precision_mean": float(chosen["phishing_precision_mean"]),
            "pr_auc_mean": float(chosen["pr_auc_mean"]),
            "fp_per_1000_legitimate_mean": float(chosen["fp_per_1000_legitimate_mean"]),
            "mean_training_rows": float(chosen["mean_training_rows"]),
        },
        "rationale": (
            f"Ratio {selected_ratio} selected by pre-registered policy: satisfies primary requirements "
            f"and diversity tolerances; ranked on secondary objectives with parsimony toward smaller "
            f"training set when practically equivalent."
        ),
        "parsimony_applied": len(equivalent) > 1,
    }


def write_methodology(project_root: Path, policy: dict[str, Any]) -> None:
    content = f"""# EXP05 — Training-Ratio Confirmation Methodology

**Experiment ID:** `{EXPERIMENT_ID}`  
**Version:** `{EXPERIMENT_VERSION}`

## Research question

What TRAIN negative-to-positive ratio provides the best defensible trade-off between phishing
detection, false-positive burden, negative-data diversity, computational cost, and future
adaptive-learning practicality?

## Prior evidence

- EXP04 broad sweep: candidate region 1:5–1:10 (`TRAINING_RATIO_INCONCLUSIVE`)
- Notebook 05 EDA: source-shortcut risk, URL/HTML diagnostics, composition stability

## Pre-registered selection policy

```json
{json.dumps(policy, indent=2)}
```

## Experimental design

- Finer ratios: 1:4 through 1:12 plus NATURAL reference control
- TRAIN-only nested leakage-group sampling (source × subtype stratification)
- Seeds: 42–46
- Fixed TF-IDF + Logistic Regression probe (same as EXP04)
- PRIMARY analysis: threshold 0.5
- SENSITIVITY analysis: predefined validation threshold grid (diagnostic only)

## Boundaries

EXP05 produces **TRAINING_RATIO_POLICY_EVIDENCE** only.

It does **not** freeze a production training subset, train a production model, or evaluate TEST.
"""
    (project_root / REPORT_DIR_REL / "methodology.md").write_text(content, encoding="utf-8")


def _save_tradeoff_plot(aggregate_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for _, row in aggregate_df.iterrows():
        ax.scatter(
            row["false_positives_mean"],
            row["phishing_recall_mean"],
            s=80,
            label=row["ratio_name"],
        )
        ax.annotate(row["ratio_name"], (row["false_positives_mean"], row["phishing_recall_mean"]))
    ax.set_xlabel("Mean false positives (validation)")
    ax.set_ylabel("Mean phishing recall")
    ax.set_title("EXP05 recall vs false-positive trade-off (threshold=0.5)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_exp05_training_ratio_confirmation(
    project_root: Path,
    *,
    seeds: list[int] | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    project_root = Path(project_root)
    report_dir = project_root / REPORT_DIR_REL
    figures_dir = project_root / FIGURES_DIR_REL

    policy = preregistered_selection_policy()
    if write_outputs:
        report_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "preregistered_selection_policy.json").write_text(
            json.dumps(policy, indent=2), encoding="utf-8"
        )

    verification = verify_frozen_inputs(project_root)
    pre_hashes = {
        "train_sha256": verification["train_sha256"],
        "validation_sha256": verification["validation_sha256"],
        "test_sha256": verification["test_sha256"],
    }

    train = pd.read_csv(project_root / "datasets/processed/emails/splits/email_corpus_v1_train.csv", low_memory=False)
    validation = pd.read_csv(
        project_root / "datasets/processed/emails/splits/email_corpus_v1_validation.csv", low_memory=False
    )

    positives = train[train["binary_label"] == BINARY_POSITIVE].copy()
    negatives = train[train["binary_label"] == BINARY_NEGATIVE].copy()
    groups = build_negative_group_table(negatives)
    baseline = natural_source_subtype_baseline(negatives)

    seeds = seeds or DEFAULT_SAMPLING_SEEDS
    composition_rows_list: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    diversity_rows: list[dict[str, Any]] = []
    neg_error_rows: list[dict[str, Any]] = []
    pos_error_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    nested_checks: list[dict[str, Any]] = []

    for seed in seeds:
        nested = build_nested_samples_for_seed(groups, seed)
        nested_checks.append({"seed": seed, **verify_nested_membership(nested)})

        for cfg in RATIO_CONFIGS:
            ratio_name = cfg["ratio_name"]
            selected = nested[ratio_name]
            composition_rows_list.append(
                composition_rows(
                    negatives,
                    selected,
                    ratio_name=ratio_name,
                    seed=seed,
                    target_negatives=cfg["target_negatives"],
                    target_ratio_label=cfg["target_ratio_label"],
                )
            )
            diversity_rows.append(
                diversity_diagnostics(
                    negatives, selected, ratio_name=ratio_name, seed=seed, baseline=baseline
                )
            )

            metrics, neg_diag, pos_diag, y_prob, y_val = train_evaluate_with_probs(
                positives,
                negatives,
                validation,
                selected,
                ratio_name=ratio_name,
                seed=seed,
                threshold=PRIMARY_THRESHOLD,
            )
            result_rows.append(metrics)
            neg_error_rows.extend(neg_diag)
            pos_error_rows.extend(pos_diag)
            confusion_rows.append(
                {
                    "ratio_name": ratio_name,
                    "seed": seed,
                    "true_positives": metrics["true_positives"],
                    "true_negatives": metrics["true_negatives"],
                    "false_positives": metrics["false_positives"],
                    "false_negatives": metrics["false_negatives"],
                }
            )
            cost_rows.append(
                {
                    "ratio_name": ratio_name,
                    "seed": seed,
                    "training_rows": metrics["training_rows"],
                    "training_negatives": metrics["training_negatives"],
                    "vectorize_time_sec": metrics["vectorize_time_sec"],
                    "train_time_sec": metrics["train_time_sec"],
                    "validation_inference_time_sec": metrics["validation_inference_time_sec"],
                    "tfidf_vocabulary_size": metrics["tfidf_vocabulary_size"],
                    "sparse_train_shape": metrics["sparse_train_shape"],
                    "baseline_reduction_pct_vs_natural": round(
                        100 * (1 - metrics["training_rows"] / (TRAIN_POSITIVE + TRAIN_NEGATIVE)), 4
                    ),
                }
            )

            if seed == 42:
                threshold_rows.extend(
                    threshold_sensitivity_from_probs(y_val, y_prob, ratio_name=ratio_name, seed=seed)
                )

    composition_df = pd.DataFrame(composition_rows_list)
    results_df = pd.DataFrame(result_rows)
    aggregate_df = aggregate_metrics(results_df)
    diversity_df = pd.DataFrame(diversity_rows)
    cost_df = pd.DataFrame(cost_rows)
    diminishing_df = diminishing_returns_analysis(aggregate_df, composition_df, cost_df)
    final_assessment = apply_selection_policy(aggregate_df, diversity_df, cost_df, policy)

    post_hashes = {
        "unchanged": (
            sha256_file(project_root / TRAIN_REL) == pre_hashes["train_sha256"]
            and sha256_file(project_root / VALIDATION_REL) == pre_hashes["validation_sha256"]
            and sha256_file(project_root / TEST_REL) == pre_hashes["test_sha256"]
        ),
        "train_sha256": verification["train_sha256"],
        "validation_sha256": verification["validation_sha256"],
        "test_sha256": verification["test_sha256"],
        "test_content_loaded": False,
    }

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_version": EXPERIMENT_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_input_verification": verification,
        "preregistered_selection_policy": policy,
        "nested_sampling_checks": nested_checks,
        "final_ratio_assessment": final_assessment,
        "status": final_assessment["status"],
        "test_isolation": {
            "test_content_loaded": False,
            "test_evaluation_performed": False,
        },
        "source_shortcut_note": (
            "Perfect source/class separation remains; ratio selection cannot remove source-shortcut "
            "risk and does not prove semantic phishing generalisation."
        ),
        "post_experiment_invariants": post_hashes,
        "recommended_next_step": (
            "Controlled freeze of TRAIN-only negative subset matching selected ratio policy evidence, "
            "followed by baseline NLP feature-engineering and model-comparison stage."
            if final_assessment["status"] != "TRAINING_RATIO_INCONCLUSIVE"
            else "Refine selection criteria or extend ratio grid before freezing training subset."
        ),
        "python_version": sys.version,
        "platform": platform.platform(),
    }

    if write_outputs:
        write_methodology(project_root, policy)
        composition_df.to_csv(report_dir / "ratio_sampling_composition.csv", index=False)
        results_df.to_csv(report_dir / "ratio_seed_results.csv", index=False)
        aggregate_df.to_csv(report_dir / "ratio_aggregate_metrics.csv", index=False)
        pd.DataFrame(confusion_rows).to_csv(report_dir / "ratio_confusion_metrics.csv", index=False)
        pd.DataFrame(neg_error_rows).to_csv(report_dir / "ratio_source_error_analysis.csv", index=False)
        pd.DataFrame(pos_error_rows).to_csv(report_dir / "ratio_positive_error_analysis.csv", index=False)
        pd.DataFrame(threshold_rows).to_csv(report_dir / "threshold_sensitivity.csv", index=False)
        diversity_df.to_csv(report_dir / "ratio_diversity_diagnostics.csv", index=False)
        cost_df.to_csv(report_dir / "computational_cost.csv", index=False)
        diminishing_df.to_csv(report_dir / "diminishing_returns_analysis.csv", index=False)
        (report_dir / "final_ratio_assessment.json").write_text(
            json.dumps(final_assessment, indent=2), encoding="utf-8"
        )
        (report_dir / "experiment_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )

        # source/subtype composition tables
        source_rows = []
        subtype_rows = []
        natural_row = composition_df[(composition_df["ratio_name"] == "NATURAL") & (composition_df["seed"] == 42)].iloc[0]
        for _, row in composition_df[composition_df["seed"] == 42].iterrows():
            for col in row.index:
                if col.startswith("source_") and col.endswith("_pct") and pd.notna(row[col]):
                    source = col.replace("source_", "").replace("_pct", "")
                    source_rows.append(
                        {
                            "ratio_name": row["ratio_name"],
                            "source_dataset": source,
                            "count": row.get(f"source_{source}"),
                            "pct": row[col],
                            "natural_pct": natural_row.get(f"source_{source}_pct"),
                            "delta_pp": round((row[col] - natural_row.get(f"source_{source}_pct", 0)) * 100, 4),
                        }
                    )
                if col.startswith("subtype_") and col.endswith("_pct") and pd.notna(row[col]):
                    subtype = col.replace("subtype_", "").replace("_pct", "")
                    subtype_rows.append(
                        {
                            "ratio_name": row["ratio_name"],
                            "negative_subtype": subtype,
                            "count": row.get(f"subtype_{subtype}"),
                            "pct": row[col],
                            "natural_pct": natural_row.get(f"subtype_{subtype}_pct"),
                            "delta_pp": round((row[col] - natural_row.get(f"subtype_{subtype}_pct", 0)) * 100, 4),
                        }
                    )
        pd.DataFrame(source_rows).to_csv(report_dir / "ratio_source_composition.csv", index=False)
        pd.DataFrame(subtype_rows).to_csv(report_dir / "ratio_subtype_composition.csv", index=False)

        _save_tradeoff_plot(aggregate_df, figures_dir / "exp05_recall_fp_tradeoff.png")

    return summary
