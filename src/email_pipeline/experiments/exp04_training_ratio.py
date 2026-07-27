"""EXP04 — TRAIN class-ratio / negative-sampling experiment (validation-only evaluation)."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from email_pipeline.preprocessing import sha256_file

EXPERIMENT_ID = "EXP_EMAIL_04"
EXPERIMENT_NAME = "TRAINING_CLASS_RATIO_NEGATIVE_SAMPLING"
EXPERIMENT_VERSION = "exp04_training_ratio_v1"
REPORT_DIR_REL = "reports/email_training/experiments/exp04_training_ratio"

CORPUS_MANIFEST_REL = "datasets/processed/emails/email_corpus_v1_manifest.json"
PARTITION_MANIFEST_REL = "datasets/processed/emails/email_corpus_v1_partition_manifest.json"
TRAIN_REL = "datasets/processed/emails/splits/email_corpus_v1_train.csv"
VALIDATION_REL = "datasets/processed/emails/splits/email_corpus_v1_validation.csv"
TEST_REL = "datasets/processed/emails/splits/email_corpus_v1_test.csv"

BINARY_POSITIVE = "PHISHING"
BINARY_NEGATIVE = "NON_PHISHING"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0

TRAIN_TOTAL = 45214
TRAIN_POSITIVE = 1045
TRAIN_NEGATIVE = 44169
VALIDATION_TOTAL = 9689
VALIDATION_POSITIVE = 224
VALIDATION_NEGATIVE = 9465

EXPECTED_CORPUS_SHA256 = (
    "6568ce10c53f65b1a41fb654828ba212ef2d2a6596e6da06beb46a7bdae5e614"
)
EXPECTED_TRAIN_SHA256 = (
    "f2a2cda61fab88f5af8931964e664073702ec1b963b2242afe4b15a5117e0751"
)
EXPECTED_VALIDATION_SHA256 = (
    "f30a31dae66d5811b826083d650b595253e6b5cf02360d2e32cc4c5286b0c7fe"
)
EXPECTED_TEST_SHA256 = (
    "d417b5e5a9c422b53fb518df6b043174b0aed15b0c7336e6648c3aea4dc8bd0d"
)

RATIO_CONFIGS: list[dict[str, Any]] = [
    {"ratio_name": "1_1", "target_negatives": 1045, "target_ratio_label": "1:1"},
    {"ratio_name": "1_2", "target_negatives": 2090, "target_ratio_label": "1:2"},
    {"ratio_name": "1_5", "target_negatives": 5225, "target_ratio_label": "1:5"},
    {"ratio_name": "1_10", "target_negatives": 10450, "target_ratio_label": "1:10"},
    {"ratio_name": "1_20", "target_negatives": 20900, "target_ratio_label": "1:20"},
    {"ratio_name": "NATURAL", "target_negatives": TRAIN_NEGATIVE, "target_ratio_label": "~1:42.27"},
]

DEFAULT_SAMPLING_SEEDS = [42, 43, 44, 45, 46]

TFIDF_CONFIG: dict[str, Any] = {
    "lowercase": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 50000,
    "strip_accents": "unicode",
    "sublinear_tf": True,
    "dtype": np.float32,
}

LOGISTIC_REGRESSION_CONFIG: dict[str, Any] = {
    "solver": "liblinear",
    "penalty": "l2",
    "C": 1.0,
    "class_weight": None,
    "max_iter": 2000,
    "random_state": 42,
}

DECISION_THRESHOLD = 0.5


class Exp04Error(Exception):
    """Raised when EXP04 invariants or frozen-input verification fails."""


def verify_frozen_inputs(project_root: Path) -> dict[str, Any]:
    project_root = Path(project_root)
    errors: list[str] = []

    corpus_manifest_path = project_root / CORPUS_MANIFEST_REL
    partition_manifest_path = project_root / PARTITION_MANIFEST_REL
    train_path = project_root / TRAIN_REL
    validation_path = project_root / VALIDATION_REL
    test_path = project_root / TEST_REL

    for path in (corpus_manifest_path, partition_manifest_path, train_path, validation_path, test_path):
        if not path.exists():
            errors.append(f"missing required artifact: {path}")

    if errors:
        raise Exp04Error("\n".join(errors))

    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    partition_manifest = json.loads(partition_manifest_path.read_text(encoding="utf-8"))

    train_sha = sha256_file(train_path)
    validation_sha = sha256_file(validation_path)
    test_sha = sha256_file(test_path)

    if corpus_manifest.get("corpus_version") != "email_corpus_v1":
        errors.append("unexpected corpus version")
    if partition_manifest.get("partition_version") != "email_partition_v1":
        errors.append("unexpected partition version")
    if partition_manifest.get("partition_freeze_status") != "FROZEN":
        errors.append("partition not frozen")
    if corpus_manifest.get("corpus_path") and sha256_file(project_root / corpus_manifest["corpus_path"]) != EXPECTED_CORPUS_SHA256:
        errors.append("corpus SHA mismatch")
    if train_sha != EXPECTED_TRAIN_SHA256:
        errors.append(f"train SHA mismatch: {train_sha}")
    if validation_sha != EXPECTED_VALIDATION_SHA256:
        errors.append(f"validation SHA mismatch: {validation_sha}")
    if test_sha != EXPECTED_TEST_SHA256:
        errors.append(f"test SHA mismatch: {test_sha}")

    train = pd.read_csv(train_path, usecols=["source_record_id", "binary_label", "leakage_group_id"])
    validation = pd.read_csv(
        validation_path, usecols=["source_record_id", "binary_label", "leakage_group_id"]
    )

    if len(train) != TRAIN_TOTAL:
        errors.append(f"train rows {len(train)} != {TRAIN_TOTAL}")
    if len(validation) != VALIDATION_TOTAL:
        errors.append(f"validation rows {len(validation)} != {VALIDATION_TOTAL}")

    train_pos = int((train["binary_label"] == BINARY_POSITIVE).sum())
    train_neg = int((train["binary_label"] == BINARY_NEGATIVE).sum())
    val_pos = int((validation["binary_label"] == BINARY_POSITIVE).sum())
    val_neg = int((validation["binary_label"] == BINARY_NEGATIVE).sum())

    if train_pos != TRAIN_POSITIVE:
        errors.append(f"train phishing {train_pos} != {TRAIN_POSITIVE}")
    if train_neg != TRAIN_NEGATIVE:
        errors.append(f"train non-phishing {train_neg} != {TRAIN_NEGATIVE}")
    if val_pos != VALIDATION_POSITIVE:
        errors.append(f"validation phishing {val_pos} != {VALIDATION_POSITIVE}")
    if val_neg != VALIDATION_NEGATIVE:
        errors.append(f"validation non-phishing {val_neg} != {VALIDATION_NEGATIVE}")

    train_ids = set(train["source_record_id"].astype(str))
    val_ids = set(validation["source_record_id"].astype(str))
    if train_ids & val_ids:
        errors.append(f"train-validation record overlap: {len(train_ids & val_ids)}")

    train_groups = set(train["leakage_group_id"].astype(str))
    val_groups = set(validation["leakage_group_id"].astype(str))
    if train_groups & val_groups:
        errors.append(f"train-validation leakage-group overlap: {len(train_groups & val_groups)}")

    if errors:
        raise Exp04Error("Frozen input verification failed:\n" + "\n".join(errors))

    return {
        "verification_status": "PASS",
        "corpus_manifest_sha256": sha256_file(corpus_manifest_path),
        "partition_manifest_sha256": sha256_file(partition_manifest_path),
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "test_sha256": test_sha,
        "test_content_loaded": False,
        "train_counts": {"total": len(train), "phishing": train_pos, "non_phishing": train_neg},
        "validation_counts": {"total": len(validation), "phishing": val_pos, "non_phishing": val_neg},
    }


def prepare_text(df: pd.DataFrame) -> pd.Series:
    subject = df["subject_original"].fillna("").astype(str)
    body = df["body_original"].fillna("").astype(str)
    return subject + "\n" + body


def build_negative_group_table(negatives: pd.DataFrame) -> pd.DataFrame:
    groups = (
        negatives.groupby("leakage_group_id", as_index=False)
        .agg(
            group_size=("source_record_id", "count"),
            source_dataset=("source_dataset", lambda s: s.value_counts().index[0]),
            negative_subtype=("negative_subtype", lambda s: s.value_counts().index[0]),
        )
        .rename(columns={"leakage_group_id": "leakage_group_id"})
    )
    groups["stratum"] = groups["source_dataset"] + "|" + groups["negative_subtype"]
    return groups.sort_values("leakage_group_id").reset_index(drop=True)


def _stratum_order(groups: pd.DataFrame, seed: int) -> list[str]:
    """Deterministic stratified interleaved ordering of leakage groups."""
    strata_groups: dict[str, list[str]] = {}
    weights: dict[str, float] = {}

    for stratum, sub in groups.groupby("stratum"):
        ordered = sub.copy()
        ordered["_key"] = [
            int(hashlib.sha256(f"{gid}:{seed}".encode()).hexdigest()[:8], 16)
            for gid in ordered["leakage_group_id"]
        ]
        ordered = ordered.sort_values(["_key", "group_size", "leakage_group_id"])
        key = str(stratum)
        strata_groups[key] = ordered["leakage_group_id"].astype(str).tolist()
        weights[key] = float(sub["group_size"].sum())

    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    pointers = {k: 0 for k in strata_groups}
    counts = {k: 0 for k in strata_groups}
    order: list[str] = []

    while any(pointers[s] < len(strata_groups[s]) for s in strata_groups):
        eligible = [s for s in strata_groups if pointers[s] < len(strata_groups[s])]
        deficits = {
            s: weights[s] * max(len(order), 1) - counts[s]
            for s in eligible
        }
        pick = max(deficits, key=deficits.get)
        order.append(strata_groups[pick][pointers[pick]])
        pointers[pick] += 1
        counts[pick] += 1

    return order


def sample_nested_negative_groups(
    groups: pd.DataFrame,
    target_negatives: int,
    *,
    seed: int,
    previous_groups: set[str] | None = None,
    group_order: list[str] | None = None,
) -> tuple[set[str], list[str]]:
    """Select atomic leakage groups toward target negative count with nesting."""
    if group_order is None:
        group_order = _stratum_order(groups, seed)

    size_lookup = groups.set_index("leakage_group_id")["group_size"].to_dict()
    all_records = int(sum(size_lookup.values()))

    if target_negatives >= all_records:
        return set(group_order), group_order

    selected = set(previous_groups or [])
    current = int(sum(size_lookup.get(g, 0) for g in selected))

    for gid in group_order:
        if gid in selected:
            continue
        if current >= target_negatives:
            break
        selected.add(gid)
        current += int(size_lookup[gid])

    return selected, group_order


def build_nested_samples_for_seed(
    groups: pd.DataFrame,
    seed: int,
) -> dict[str, set[str]]:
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


def composition_rows(
    negatives: pd.DataFrame,
    selected_groups: set[str],
    *,
    ratio_name: str,
    seed: int,
    target_negatives: int,
    target_ratio_label: str,
) -> dict[str, Any]:
    sub = negatives[negatives["leakage_group_id"].astype(str).isin(selected_groups)]
    actual_neg = len(sub)
    actual_ratio = round(actual_neg / TRAIN_POSITIVE, 4)
    row: dict[str, Any] = {
        "ratio_name": ratio_name,
        "target_ratio_label": target_ratio_label,
        "seed": seed,
        "requested_negatives": target_negatives,
        "actual_negatives": actual_neg,
        "actual_phishing": TRAIN_POSITIVE,
        "actual_total_rows": TRAIN_POSITIVE + actual_neg,
        "actual_ratio_neg_to_pos": actual_ratio,
        "negative_leakage_groups": int(sub["leakage_group_id"].nunique()),
    }
    for source, cnt in sub["source_dataset"].value_counts().items():
        row[f"source_{source}"] = int(cnt)
        row[f"source_{source}_pct"] = round(cnt / actual_neg, 6) if actual_neg else None
    for subtype, cnt in sub["negative_subtype"].value_counts().items():
        row[f"subtype_{subtype}"] = int(cnt)
        row[f"subtype_{subtype}_pct"] = round(cnt / actual_neg, 6) if actual_neg else None
    return row


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    negatives = int((y_true == 0).sum())
    fp_per_1000 = round(1000 * fp / negatives, 4) if negatives else None

    return {
        "phishing_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "phishing_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "phishing_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "accuracy": round(float((y_pred == y_true).mean()), 6),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "false_positive_rate": round(float(fpr), 6) if fpr is not None else None,
        "specificity": round(float(specificity), 6) if specificity is not None else None,
        "fp_per_1000_legitimate": fp_per_1000,
    }


def train_evaluate_configuration(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    validation: pd.DataFrame,
    selected_groups: set[str],
    *,
    ratio_name: str,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)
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
            "decision_threshold": DECISION_THRESHOLD,
        }
    )
    diagnostics = source_validation_diagnostics(validation, y_pred, y_val)
    return metrics, diagnostics


def source_validation_diagnostics(
    validation: pd.DataFrame,
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    val = validation.copy()
    val["y_true"] = y_true
    val["y_pred"] = y_pred
    val["fp"] = (val["y_true"] == 0) & (val["y_pred"] == 1)
    val["fn"] = (val["y_true"] == 1) & (val["y_pred"] == 0)

    for source, sub in val.groupby("source_dataset"):
        n = len(sub)
        fp = int(sub["fp"].sum())
        fn = int(sub["fn"].sum())
        rows.append(
            {
                "source_dataset": source,
                "validation_records": n,
                "false_positives": fp,
                "false_negatives": fn,
                "fp_rate_within_source": round(fp / n, 6) if n else None,
            }
        )

    pos = val[val["y_true"] == 1]
    for pool, sub in pos.groupby(pos["positive_pool"].fillna("REAL_PHISHING_POOL")):
        fn = int(sub["fn"].sum())
        rows.append(
            {
                "source_dataset": f"POSITIVE_POOL:{pool}",
                "validation_records": len(sub),
                "false_positives": 0,
                "false_negatives": fn,
                "fp_rate_within_source": None,
            }
        )
    return rows


def aggregate_metrics(results_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "phishing_precision",
        "phishing_recall",
        "phishing_f1",
        "pr_auc",
        "roc_auc",
        "balanced_accuracy",
        "false_positives",
        "false_negatives",
        "fp_per_1000_legitimate",
    ]
    rows: list[dict[str, Any]] = []
    for ratio_name, sub in results_df.groupby("ratio_name"):
        row: dict[str, Any] = {"ratio_name": ratio_name, "n_runs": len(sub)}
        for col in metric_cols:
            row[f"{col}_mean"] = round(float(sub[col].mean()), 6)
            row[f"{col}_std"] = round(float(sub[col].std(ddof=0)), 6)
            row[f"{col}_min"] = round(float(sub[col].min()), 6)
            row[f"{col}_max"] = round(float(sub[col].max()), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def diminishing_returns_analysis(aggregate_df: pd.DataFrame, composition_df: pd.DataFrame) -> pd.DataFrame:
    order = [c["ratio_name"] for c in RATIO_CONFIGS]
    agg = aggregate_df.set_index("ratio_name").loc[order].reset_index()
    comp = (
        composition_df[composition_df["seed"] == 42]
        .set_index("ratio_name")
        .loc[order]
        .reset_index()
    )
    rows: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    for _, arow in agg.iterrows():
        crow = comp[comp["ratio_name"] == arow["ratio_name"]].iloc[0]
        row = {
            "ratio_name": arow["ratio_name"],
            "actual_negatives": int(crow["actual_negatives"]),
            "phishing_recall_mean": arow["phishing_recall_mean"],
            "phishing_precision_mean": arow["phishing_precision_mean"],
            "phishing_f1_mean": arow["phishing_f1_mean"],
            "pr_auc_mean": arow["pr_auc_mean"],
            "false_positives_mean": arow["false_positives_mean"],
            "false_negatives_mean": arow["false_negatives_mean"],
        }
        if prev is not None:
            row["delta_negatives"] = row["actual_negatives"] - prev["actual_negatives"]
            row["delta_recall"] = round(row["phishing_recall_mean"] - prev["phishing_recall_mean"], 6)
            row["delta_precision"] = round(row["phishing_precision_mean"] - prev["phishing_precision_mean"], 6)
            row["delta_f1"] = round(row["phishing_f1_mean"] - prev["phishing_f1_mean"], 6)
            row["delta_pr_auc"] = round(row["pr_auc_mean"] - prev["pr_auc_mean"], 6)
            row["delta_false_positives"] = round(row["false_positives_mean"] - prev["false_positives_mean"], 6)
            row["delta_false_negatives"] = round(row["false_negatives_mean"] - prev["false_negatives_mean"], 6)
        rows.append(row)
        prev = row
    return pd.DataFrame(rows)


def select_recommendation(aggregate_df: pd.DataFrame, diminishing_df: pd.DataFrame) -> dict[str, Any]:
    """Evidence-based ratio assessment without automatic smallest/highest-F1 selection."""
    natural = aggregate_df[aggregate_df["ratio_name"] == "NATURAL"].iloc[0]
    candidates = aggregate_df[aggregate_df["ratio_name"] != "NATURAL"].copy()

    # Score region: prioritize phishing recall and PR-AUC while penalising FP burden and instability
    candidates["score"] = (
        candidates["phishing_recall_mean"] * 2.0
        + candidates["pr_auc_mean"] * 2.0
        + candidates["phishing_f1_mean"]
        - candidates["false_positives_mean"] / 5000.0
        - candidates["phishing_recall_std"] * 0.5
    )
    best = candidates.sort_values("score", ascending=False).iloc[0]

    recall_gap = natural["phishing_recall_mean"] - best["phishing_recall_mean"]
    pr_gap = natural["pr_auc_mean"] - best["pr_auc_mean"]
    fp_saving = natural["false_positives_mean"] - best["false_positives_mean"]

    # Check diminishing returns on last step toward NATURAL
    last_step = diminishing_df.dropna(subset=["delta_recall"]).iloc[-1] if len(diminishing_df) > 1 else None
    natural_marginal_small = (
        last_step is not None
        and abs(float(last_step["delta_recall"])) < 0.02
        and abs(float(last_step["delta_pr_auc"])) < 0.01
    )

    supported = False
    candidate_ratio = None
    rationale_parts: list[str] = []

    if recall_gap <= 0.03 and pr_gap <= 0.02 and best["false_positives_mean"] <= natural["false_positives_mean"]:
        supported = True
        candidate_ratio = str(best["ratio_name"])
        rationale_parts.append(
            f"Ratio {candidate_ratio} matches NATURAL validation discrimination within small tolerance "
            f"(recall gap={recall_gap:.4f}, PR-AUC gap={pr_gap:.4f}) with lower or comparable false-positive burden."
        )
    elif natural_marginal_small and recall_gap > 0.03:
        supported = True
        candidate_ratio = "1_10_to_1_20"
        rationale_parts.append(
            "Diminishing-return analysis shows limited validation gains from the largest negative increments; "
            "the 1:10–1:20 region preserves most discrimination with lower computational cost."
        )
    else:
        rationale_parts.append(
            "No single ratio dominates across recall, PR-AUC, false-positive burden, and seed stability."
        )

    status = "TRAINING_RATIO_CANDIDATE_SUPPORTED" if supported else "TRAINING_RATIO_INCONCLUSIVE"
    return {
        "status": status,
        "candidate_ratio_or_region": candidate_ratio,
        "natural_reference": {
            "phishing_recall_mean": float(natural["phishing_recall_mean"]),
            "pr_auc_mean": float(natural["pr_auc_mean"]),
            "false_positives_mean": float(natural["false_positives_mean"]),
        },
        "best_scored_non_natural": {
            "ratio_name": str(best["ratio_name"]),
            "phishing_recall_mean": float(best["phishing_recall_mean"]),
            "pr_auc_mean": float(best["pr_auc_mean"]),
            "false_positives_mean": float(best["false_positives_mean"]),
            "phishing_recall_std": float(best["phishing_recall_std"]),
        },
        "rationale": " ".join(rationale_parts),
        "next_step": (
            "Proceed to a controlled training-subset design review using the supported ratio/region, "
            "followed by threshold-selection experiment on VALIDATION only."
            if supported
            else "Run a follow-up experiment with finer ratios around the 1:10–1:20 region and optional "
            "source-stratified validation diagnostics before selecting a baseline training subset."
        ),
    }


def write_methodology(project_root: Path) -> None:
    content = f"""# EXP04 — Training Class-Ratio / Negative-Sampling Methodology

**Experiment ID:** `{EXPERIMENT_ID}`  
**Version:** `{EXPERIMENT_VERSION}`

## Research question

How does the amount of non-phishing training data affect phishing-detection performance when
the phishing training population is held constant and evaluation uses the unchanged natural
validation partition?

## Scope

- **TRAIN-only** negative subsampling from the frozen TRAIN population
- **VALIDATION-only** evaluation (natural distribution, no rebalancing)
- **TEST not loaded** for modelling, selection, or diagnostics

## Sampling design

1. Atomic unit: `leakage_group_id` (negative groups never split)
2. All 1,045 TRAIN phishing records included in every configuration
3. Nested negative subsets across ratios where feasible
4. Deterministic stratified group ordering by source × subtype with seeds 42–46
5. Exact negative counts approximate targets because groups are atomic

## Model control

- Text: `subject_original + "\\n" + body_original`
- Features: fixed TF-IDF configuration (fit on sampled TRAIN only)
- Classifier: fixed Logistic Regression without `class_weight='balanced'`
- Threshold: fixed 0.5 (no per-ratio threshold tuning)

## TF-IDF configuration

```json
{json.dumps(TFIDF_CONFIG, indent=2, default=str)}
```

## Logistic Regression configuration

```json
{json.dumps(LOGISTIC_REGRESSION_CONFIG, indent=2, default=str)}
```

## Decision policy

This experiment compares **training-data configurations**, not tuned decision rules.
Threshold optimisation is deferred to a later experiment after a training subset is selected.
"""
    (project_root / REPORT_DIR_REL / "methodology.md").write_text(content, encoding="utf-8")


def verify_post_experiment_invariants(project_root: Path, pre_hashes: dict[str, str]) -> dict[str, Any]:
    post = {
        "train_sha256": sha256_file(project_root / TRAIN_REL),
        "validation_sha256": sha256_file(project_root / VALIDATION_REL),
        "test_sha256": sha256_file(project_root / TEST_REL),
        "corpus_sha256": sha256_file(
            project_root / json.loads((project_root / CORPUS_MANIFEST_REL).read_text())["corpus_path"]
        ),
    }
    unchanged = all(post[k] == pre_hashes[k] for k in pre_hashes)
    return {"unchanged": unchanged, "post_hashes": post}


def run_exp04_training_ratio(
    project_root: Path,
    *,
    seeds: list[int] | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    project_root = Path(project_root)
    report_dir = project_root / REPORT_DIR_REL
    if write_outputs:
        report_dir.mkdir(parents=True, exist_ok=True)

    verification = verify_frozen_inputs(project_root)
    pre_hashes = {
        "train_sha256": verification["train_sha256"],
        "validation_sha256": verification["validation_sha256"],
        "test_sha256": verification["test_sha256"],
        "corpus_sha256": EXPECTED_CORPUS_SHA256,
    }

    train = pd.read_csv(project_root / TRAIN_REL, low_memory=False)
    validation = pd.read_csv(project_root / VALIDATION_REL, low_memory=False)

    positives = train[train["binary_label"] == BINARY_POSITIVE].copy()
    negatives = train[train["binary_label"] == BINARY_NEGATIVE].copy()
    groups = build_negative_group_table(negatives)

    composition_rows_list: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    source_diag_rows: list[dict[str, Any]] = []

    seeds = seeds or DEFAULT_SAMPLING_SEEDS

    for seed in seeds:
        nested = build_nested_samples_for_seed(groups, seed)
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
            metrics, diagnostics = train_evaluate_configuration(
                positives,
                negatives,
                validation,
                selected,
                ratio_name=ratio_name,
                seed=seed,
            )
            result_rows.append(metrics)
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
                    "tfidf_vocabulary_size": metrics["tfidf_vocabulary_size"],
                    "sparse_train_shape": metrics["sparse_train_shape"],
                    "vectorize_time_sec": metrics["vectorize_time_sec"],
                    "train_time_sec": metrics["train_time_sec"],
                    "validation_inference_time_sec": metrics["validation_inference_time_sec"],
                }
            )

            if seed == 42:
                for diag in diagnostics:
                    diag["ratio_name"] = ratio_name
                    source_diag_rows.append(diag)

    composition_df = pd.DataFrame(composition_rows_list)
    results_df = pd.DataFrame(result_rows)
    aggregate_df = aggregate_metrics(results_df)
    diminishing_df = diminishing_returns_analysis(aggregate_df, composition_df)
    recommendation = select_recommendation(aggregate_df, diminishing_df)

    post_check = verify_post_experiment_invariants(project_root, pre_hashes)
    if not post_check["unchanged"]:
        raise Exp04Error("Frozen artifacts changed during EXP04 execution")

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_version": EXPERIMENT_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_input_verification": verification,
        "test_isolation": {
            "test_csv_loaded": False,
            "test_evaluation_performed": False,
            "test_used_for_selection": False,
        },
        "sampling_methodology": {
            "atomic_unit": "leakage_group_id",
            "nested": True,
            "stratified_by": ["source_dataset", "negative_subtype"],
            "seeds": seeds,
            "ratios": RATIO_CONFIGS,
        },
        "model_configuration": {
            "tfidf": TFIDF_CONFIG,
            "logistic_regression": LOGISTIC_REGRESSION_CONFIG,
            "decision_threshold": DECISION_THRESHOLD,
        },
        "recommendation": recommendation,
        "post_experiment_invariants": post_check,
        "python_version": sys.version,
        "platform": platform.platform(),
    }

    if write_outputs:
        write_methodology(project_root)
        composition_df.to_csv(report_dir / "ratio_sampling_composition.csv", index=False)
        results_df.to_csv(report_dir / "ratio_seed_results.csv", index=False)
        aggregate_df.to_csv(report_dir / "ratio_aggregate_metrics.csv", index=False)
        pd.DataFrame(confusion_rows).to_csv(report_dir / "ratio_confusion_metrics.csv", index=False)
        pd.DataFrame(source_diag_rows).to_csv(
            report_dir / "validation_source_error_analysis.csv", index=False
        )
        pd.DataFrame(cost_rows).to_csv(report_dir / "computational_cost.csv", index=False)
        diminishing_df.to_csv(report_dir / "diminishing_returns_analysis.csv", index=False)

        # source/subtype diagnostic tables
        source_rows = []
        subtype_rows = []
        natural = composition_df[(composition_df["ratio_name"] == "NATURAL") & (composition_df["seed"] == 42)].iloc[0]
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
                            "natural_pct": natural.get(f"source_{source}_pct"),
                            "pct_delta_vs_natural": round(row[col] - natural.get(f"source_{source}_pct", 0), 6),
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
                            "natural_pct": natural.get(f"subtype_{subtype}_pct"),
                            "pct_delta_vs_natural": round(row[col] - natural.get(f"subtype_{subtype}_pct", 0), 6),
                        }
                    )
        pd.DataFrame(source_rows).to_csv(report_dir / "ratio_source_diagnostics.csv", index=False)
        pd.DataFrame(subtype_rows).to_csv(report_dir / "ratio_subtype_diagnostics.csv", index=False)

        (report_dir / "experiment_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )

    return summary
