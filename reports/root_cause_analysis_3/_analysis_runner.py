"""One-off analysis runner for post-D-dev RCA (not part of production code)."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN, TRAIN_CSV_PATH, VALIDATION_CSV_PATH
from src.ml.nb09_experiment import STREAM_DIR, extract_or_load_features, load_tier_stream

ROOT = PROJECT_ROOT
OUT = ROOT / "reports/root_cause_analysis_3"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

regime_raw = pd.read_csv(ROOT / "reports/experiment_d/dev/regime_metrics.csv")
cand = pd.read_csv(ROOT / "reports/experiment_d/dev/candidate_metrics.csv")
rwr = pd.read_csv(ROOT / "reports/experiment_d/dev/rwr_window_composition.csv")
summary = json.loads((ROOT / "reports/experiment_d/dev/experiment_summary.json").read_text())

train = pd.read_csv(TRAIN_CSV_PATH, usecols=["url", TARGET_COLUMN], low_memory=False)
val = pd.read_csv(VALIDATION_CSV_PATH, usecols=["url", TARGET_COLUMN], low_memory=False)
hard_stream = load_tier_stream("hard", stream_dir=STREAM_DIR).iloc[:10000].reset_index(drop=True)


def parse_metrics(s: object) -> dict:
    if pd.isna(s):
        return {}
    return ast.literal_eval(str(s))


for col in ["deployed", "candidate"]:
    regime_raw[col + "_parsed"] = regime_raw[col].map(parse_metrics)

# PART 1 — overlap audit
overlap_rows = []
tier_offsets = {"easy": 0, "medium": 10000, "hard": 20000}
for _, r in rwr.iterrows():
    tier = r["tier"]
    i = int(r["row_in_tier"])
    rs, re = max(0, i - 499), i
    regime_n = re - rs + 1
    g_start = tier_offsets[tier] + rs
    g_end = tier_offsets[tier] + re
    w_start = int(r["window_start_index"])
    w_end = int(r["window_end_index"])
    overlap = max(0, min(g_end, w_end) - max(g_start, w_start) + 1)
    overlap_rows.append(
        {
            "tier": tier,
            "row_in_tier": i,
            "global_stream_row": r["global_stream_row"],
            "regime_n": regime_n,
            "regime_global_start": g_start,
            "regime_global_end": g_end,
            "rwr_window_start": w_start,
            "rwr_window_end": w_end,
            "overlap_with_rwr_n": overlap,
            "overlap_fraction_of_regime": overlap / regime_n,
            "rwr_phishing_prevalence": r.get("rwr_phishing_prevalence"),
        }
    )
overlap_df = pd.DataFrame(overlap_rows)
overlap_df.to_csv(OUT / "regime_rwr_overlap_audit.csv", index=False)

# PART 2 — distributions
val_prev = float(val[TARGET_COLUMN].mean())
train_prev = float(train[TARGET_COLUMN].mean())
hard_prev = float(hard_stream["true_label"].mean())

cache_hard = ROOT / "reports/experiment_d/dev/cache/hard_features.parquet"
hard_feat = pd.read_parquet(cache_hard) if cache_hard.exists() else extract_or_load_features(
    hard_stream["url"].tolist(), cache_hard
)

val_feat = extract_or_load_features(
    val["url"].tolist(), OUT / "_cache_val_features.parquet"
)

feat_compare = []
for feat in MODEL_FEATURE_COLUMNS:
    feat_compare.append(
        {
            "feature": feat,
            "validation_mean": float(val_feat[feat].mean()),
            "hard_mean": float(hard_feat[feat].mean()),
            "validation_median": float(val_feat[feat].median()),
            "hard_median": float(hard_feat[feat].median()),
            "delta_mean_hard_minus_val": float(hard_feat[feat].mean() - val_feat[feat].mean()),
        }
    )
feat_compare_df = pd.DataFrame(feat_compare)

dist_rows = [
    {"metric": "n_samples", "validation": len(val), "hard_stream": len(hard_stream), "original_train": len(train)},
    {"metric": "phishing_prevalence", "validation": val_prev, "hard_stream": hard_prev, "original_train": train_prev},
    {"metric": "rwr_phishing_prevalence_mean", "validation": val_prev, "hard_stream": float(rwr["rwr_phishing_prevalence"].mean()), "original_train": train_prev},
    {"metric": "rwr_phishing_prevalence_hard_phase_mean", "validation": val_prev, "hard_stream": float(rwr.loc[rwr.tier == "hard", "rwr_phishing_prevalence"].mean()), "original_train": train_prev},
]
for tier, ctx in summary["contexts"].items():
    dist_rows.append(
        {
            "metric": f"{tier}_stream_prevalence",
            "validation": val_prev,
            "hard_stream": ctx["phishing_prevalence"] if tier == "hard" else np.nan,
            "original_train": train_prev,
        }
    )
dist_df = pd.DataFrame(dist_rows)
dist_df.to_csv(OUT / "validation_vs_hard_distribution.csv", index=False)
feat_compare_df.to_csv(OUT / "feature_distribution_comparison.csv", index=False)

# PART 4 — confusion matrices
hard_reg = regime_raw[regime_raw.tier == "hard"].copy()
agg = {k: 0 for k in ["dep_tp", "dep_tn", "dep_fp", "dep_fn", "cand_tp", "cand_tn", "cand_fp", "cand_fn"]}
for _, r in hard_reg.iterrows():
    d, c = r["deployed_parsed"], r["candidate_parsed"]
    agg["dep_tp"] += d.get("true_positive", 0)
    agg["dep_tn"] += d.get("true_negative", 0)
    agg["dep_fp"] += d.get("false_positive", 0)
    agg["dep_fn"] += d.get("false_negative", 0)
    agg["cand_tp"] += c.get("true_positive", 0)
    agg["cand_tn"] += c.get("true_negative", 0)
    agg["cand_fp"] += c.get("false_positive", 0)
    agg["cand_fn"] += c.get("false_negative", 0)

pos = val[TARGET_COLUMN].sum()
neg = len(val) - pos
dep_rec = cand.deployed_recall.iloc[0]
dep_prec = cand.deployed_precision.iloc[0]
last = cand.iloc[-1]
cand_rec, cand_prec = last.candidate_recall, last.candidate_precision

dep_tp = dep_rec * pos
dep_fn = pos - dep_tp
dep_fp = dep_tp / dep_prec - dep_tp
dep_tn = neg - dep_fp
cand_tp = cand_rec * pos
cand_fn = pos - cand_tp
cand_fp = cand_tp / cand_prec - cand_tp
cand_tn = neg - cand_fp

cm_rows = [
    {"evaluation_set": "static_validation", "model": "deployed", "TP": dep_tp, "TN": dep_tn, "FP": dep_fp, "FN": dep_fn},
    {"evaluation_set": "static_validation", "model": "candidate_last_retrain", "TP": cand_tp, "TN": cand_tn, "FP": cand_fp, "FN": cand_fn},
    {"evaluation_set": "hard_regime_pooled_18x500_insample", "model": "deployed", "TP": agg["dep_tp"], "TN": agg["dep_tn"], "FP": agg["dep_fp"], "FN": agg["dep_fn"]},
    {"evaluation_set": "hard_regime_pooled_18x500_insample", "model": "candidate", "TP": agg["cand_tp"], "TN": agg["cand_tn"], "FP": agg["cand_fp"], "FN": agg["cand_fn"]},
]
cm_df = pd.DataFrame(cm_rows)
for idx, row in cm_df.iterrows():
    tp, fp, fn = row.TP, row.FP, row.FN
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    cm_df.loc[idx, "precision"] = prec
    cm_df.loc[idx, "recall"] = rec
    cm_df.loc[idx, "f1"] = f1
cm_df.to_csv(OUT / "confusion_matrix_comparison.csv", index=False)

# PART 5 — deployed probability on hard stream
online = pd.read_csv(ROOT / "reports/experiment_d/dev/per_tier/hard/online_predictions.csv")
prob_rows = []
for label in [0, 1]:
    sub = online.loc[online.true_label == label, "prediction_probability"]
    prob_rows.append(
        {
            "set": "hard_stream_deployed",
            "true_label": label,
            "mean_proba": float(sub.mean()),
            "median_proba": float(sub.median()),
            "pct_predict_phishing": float((sub >= 0.5).mean()),
        }
    )
prob_df = pd.DataFrame(prob_rows)

# PART 7 — feature overlap (full hard, sample train for speed)
train_feat = extract_or_load_features(
    train["url"].tolist(), OUT / "_cache_train_features.parquet"
)


def vec_key(df: pd.DataFrame) -> pd.Series:
    return df[list(MODEL_FEATURE_COLUMNS)].round(6).astype(str).agg("|".join, axis=1)


train_keys = vec_key(train_feat)
val_keys = vec_key(val_feat)
hard_keys = vec_key(hard_feat)
train_key_label = (
    pd.DataFrame({"key": train_keys, "label": train[TARGET_COLUMN].values})
    .drop_duplicates("key")
)
train_key_set = set(train_keys)
merged = (
    pd.DataFrame({"key": hard_keys, "hard_label": hard_stream["true_label"].values})
    .drop_duplicates("key")
)
merged = merged.merge(train_key_label, on="key", how="left")
conflict = merged.dropna(subset=["label"]).loc[merged.hard_label != merged.label]
overlap_summary = pd.DataFrame(
    [
        {"metric": "hard_rows", "value": len(hard_stream)},
        {"metric": "hard_unique_feature_vectors", "value": int(hard_keys.nunique())},
        {"metric": "pct_hard_vectors_in_original_train", "value": float(hard_keys.isin(train_key_set).mean())},
        {"metric": "pct_val_vectors_in_original_train", "value": float(val_keys.isin(train_key_set).mean())},
        {"metric": "validation_unique_vectors", "value": int(val_keys.nunique())},
        {"metric": "train_unique_vectors", "value": int(train_keys.nunique())},
        {"metric": "label_conflicts_hard_vs_train_shared_vectors", "value": int(len(conflict))},
        {"metric": "shared_vector_conflict_rate", "value": float(len(conflict) / merged.key.isin(train_key_set).sum()) if merged.key.isin(train_key_set).any() else 0.0},
    ]
)
overlap_summary.to_csv(OUT / "feature_overlap_summary.csv", index=False)

# Error transitions (aggregate)
trans_hard = []
for _, r in hard_reg.iterrows():
    d, c = r["deployed_parsed"], r["candidate_parsed"]
    trans_hard.append(
        {
            "tier": "hard",
            "row_in_tier": r.row_in_tier,
            "delta_f1": r.delta_f1,
            "fn_reduction": d.get("false_negative", 0) - c.get("false_negative", 0),
            "fp_increase": c.get("false_positive", 0) - d.get("false_positive", 0),
            "tp_increase": c.get("true_positive", 0) - d.get("true_positive", 0),
            "overlap_fraction": overlap_df.loc[
                (overlap_df.tier == "hard") & (overlap_df.row_in_tier == r.row_in_tier),
                "overlap_fraction_of_regime",
            ].iloc[0],
        }
    )
trans_hard_df = pd.DataFrame(trans_hard)
trans_hard_df.to_csv(OUT / "error_transitions_hard_regime_aggregate.csv", index=False)

static_trans = pd.DataFrame(
    [
        {
            "evaluation_set": "static_validation",
            "tp_change": cand_tp - dep_tp,
            "tn_change": cand_tn - dep_tn,
            "fp_change": cand_fp - dep_fp,
            "fn_change": cand_fn - dep_fn,
        }
    ]
)
static_trans.to_csv(OUT / "error_transitions.csv", index=False)

prob_sum = pd.DataFrame(
    [
        {
            "deployed_val_precision": dep_prec,
            "candidate_val_precision": cand_prec,
            "deployed_val_recall": dep_rec,
            "candidate_val_recall": cand_rec,
            "precision_delta": cand_prec - dep_prec,
            "recall_delta": cand_rec - dep_rec,
            "hard_regime_mean_delta_f1": float(hard_reg.delta_f1.mean()),
            "hard_regime_mean_fn_reduction_per_500": float(trans_hard_df.fn_reduction.mean()),
            "hard_regime_mean_fp_increase_per_500": float(trans_hard_df.fp_increase.mean()),
            "hard_overlap_fraction_mean": float(overlap_df.loc[overlap_df.tier == "hard", "overlap_fraction_of_regime"].mean()),
        }
    ]
)
prob_sum.to_csv(OUT / "probability_shift_summary.csv", index=False)
prob_df.to_csv(OUT / "hard_stream_deployed_probability_summary.csv", index=False)

# Figures
fig, ax = plt.subplots(figsize=(8, 4))
ho = overlap_df.loc[overlap_df.tier == "hard"]
ax.plot(ho["row_in_tier"], ho["overlap_fraction_of_regime"] * 100, marker="o", color="#C62828")
ax.set_title("Regime Evaluation Window Overlap with RWR Training Corpus (Hard)", fontweight="bold")
ax.set_xlabel("Hard row_in_tier at retrain")
ax.set_ylabel("% of regime window in RWR training set")
ax.set_ylim(0, 105)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "hard_regime_train_overlap.png", dpi=160, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
prev_labels = ["Original train", "Static validation", "Hard stream", "RWR (Hard phase mean)"]
prev_vals = [
    train_prev,
    val_prev,
    hard_prev,
    float(rwr.loc[rwr.tier == "hard", "rwr_phishing_prevalence"].mean()),
]
ax.bar(prev_labels, [v * 100 for v in prev_vals], color=["#546E7A", "#1565C0", "#C62828", "#AD1457"])
ax.set_title("Phishing Prevalence Across Evaluation/Training Worlds", fontweight="bold")
ax.set_ylabel("Phishing prevalence (%)")
plt.xticks(rotation=15, ha="right")
fig.tight_layout()
fig.savefig(FIG / "prevalence_comparison.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# Print summary for report authoring
print("OVERLAP_HARD_MEAN", ho.overlap_fraction_of_regime.mean())
print("OVERLAP_ALL_MEAN", overlap_df.overlap_fraction_of_regime.mean())
print("VAL_PREV", val_prev, "HARD_PREV", hard_prev, "TRAIN_PREV", train_prev)
print("CM_STATIC", cm_df.to_string())
print("HARD_FN_RED", agg["dep_fn"] - agg["cand_fn"], "HARD_FP_INC", agg["cand_fp"] - agg["dep_fp"])
print("FEATURE_OVERLAP", overlap_summary.to_string())
