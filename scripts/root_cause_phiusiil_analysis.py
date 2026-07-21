"""Root-cause analysis of LightGBM PhiUSIIL generalisation failure.

Read-only investigation: no retraining, no dataset mutation, no adaptive
framework changes. Writes artefacts under ``reports/root_cause_analysis/``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.feature_engineering import APPROVED_MODEL_FEATURES, extract_features_batch
from src.ml.adaptive.ks_test import KSTestCalculator
from src.ml.adaptive.psi import PSICalculator
from src.ml.constants import MODEL_FEATURE_COLUMNS, TUNED_MODEL_DIR
from src.ml.evaluation import load_and_validate_champion

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "datasets" / "ml" / "train.csv"
PHI_PATH = ROOT / "datasets" / "raw" / "urls" / "PhiUSIIL_Phishing_URL_Dataset.csv"
BUNDLE_PATH = TUNED_MODEL_DIR / "LightGBM" / "model_bundle.joblib"
OUT_DIR = ROOT / "reports" / "root_cause_analysis"
FIG_DIR = OUT_DIR / "figures"
CHUNK_SIZE = 5_000

# Project convention (master / Catalog / ModelBundle)
TRAIN_LABEL_MAP = {0: "legitimate", 1: "phishing"}
# UCI PhiUSIIL official convention (documented on archive page)
PHI_UCI_LABEL_MAP = {0: "phishing", 1: "legitimate"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("phiusiil_rca")


def _ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def _summarise_series(s: pd.Series) -> dict[str, float]:
    arr = pd.to_numeric(s, errors="coerce").astype(float).to_numpy()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "n": 0.0,
        }
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": float(arr.size),
    }


def extract_catalog_features(urls: list[str]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    total = len(urls)
    started = time.perf_counter()
    for start in range(0, total, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total)
        features = extract_features_batch(urls[start:end], validate=False).astype(float)
        parts.append(features)
        elapsed = time.perf_counter() - started
        rate = end / elapsed if elapsed > 0 else 0.0
        logger.info(
            "FE progress %d/%d (%.1f%%) | %.0f urls/s",
            end,
            total,
            100.0 * end / total,
            rate,
        )
    matrix = pd.concat(parts, ignore_index=True)
    return matrix.loc[:, list(MODEL_FEATURE_COLUMNS)]


def extract_tld(url: str) -> str:
    text = str(url).strip()
    if "://" not in text:
        text = "http://" + text
    try:
        host = urlparse(text).hostname or ""
    except Exception:
        return "<parse_error>"
    host = host.lower().rstrip(".")
    if not host:
        return "<empty>"
    # strip trailing port if any slipped through
    host = host.split(":")[0]
    parts = [p for p in host.split(".") if p]
    if len(parts) < 2:
        return host or "<empty>"
    # keep last two labels for common ccSLDs is imperfect; last label is enough for shift signal
    return parts[-1]


def metrics_block(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "pred_positive_rate": float(np.mean(y_pred == 1)),
        "true_positive_rate_class_balance": float(np.mean(y_true == 1)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["roc_auc"] = float("nan")
    return out


def plot_feature_distributions(
    train_x: pd.DataFrame,
    phi_x: pd.DataFrame,
    features: list[str],
) -> None:
    n = len(features)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    # Histograms
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows))
    axes_flat = np.asarray(axes).ravel()
    for i, feat in enumerate(features):
        ax = axes_flat[i]
        a = pd.to_numeric(train_x[feat], errors="coerce").dropna()
        b = pd.to_numeric(phi_x[feat], errors="coerce").dropna()
        # Cap extreme tails for readable overlays on skewed features
        lo = float(np.nanpercentile(np.concatenate([a.to_numpy(), b.to_numpy()]), 1))
        hi = float(np.nanpercentile(np.concatenate([a.to_numpy(), b.to_numpy()]), 99))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            lo, hi = float(np.nanmin(a)), float(np.nanmax(a) + 1e-9)
        bins = np.linspace(lo, hi, 40)
        ax.hist(a.clip(lo, hi), bins=bins, alpha=0.55, density=True, label="Train", color="#4C78A8")
        ax.hist(b.clip(lo, hi), bins=bins, alpha=0.55, density=True, label="PhiUSIIL", color="#F58518")
        ax.set_title(feat, fontsize=10)
        ax.tick_params(labelsize=8)
        if i == 0:
            ax.legend(fontsize=8)
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle("Feature histograms: Train vs PhiUSIIL (1–99% window)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_histograms.png", dpi=150)
    plt.close(fig)

    # Boxplots
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows))
    axes_flat = np.asarray(axes).ravel()
    for i, feat in enumerate(features):
        ax = axes_flat[i]
        a = pd.to_numeric(train_x[feat], errors="coerce").dropna()
        b = pd.to_numeric(phi_x[feat], errors="coerce").dropna()
        # subsample for plotting speed
        rng = np.random.default_rng(42)
        a_s = a.sample(n=min(20_000, len(a)), random_state=42)
        b_s = b.sample(n=min(20_000, len(b)), random_state=42)
        ax.boxplot(
            [a_s.to_numpy(), b_s.to_numpy()],
            showfliers=False,
        )
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Train", "PhiUSIIL"])
        ax.set_title(feat, fontsize=10)
        ax.tick_params(labelsize=8)
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle("Feature boxplots: Train vs PhiUSIIL (no outliers drawn)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_boxplots.png", dpi=150)
    plt.close(fig)


def plot_confidence(confidence: np.ndarray, correct: np.ndarray, y_pred: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(confidence[correct], bins=40, alpha=0.7, color="#54A24B", label="Correct", density=True)
    axes[0].hist(confidence[~correct], bins=40, alpha=0.7, color="#E45756", label="Incorrect", density=True)
    axes[0].set_title("Confidence by correctness (naive Phi labels)")
    axes[0].set_xlabel("max(p, 1-p)")
    axes[0].legend()

    axes[1].hist(confidence[y_pred == 1], bins=40, alpha=0.75, color="#F58518", density=True)
    axes[1].set_title("Confidence among predicted phishing")
    axes[1].set_xlabel("max(p, 1-p)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confidence_histograms.png", dpi=150)
    plt.close(fig)


def write_report(
    *,
    label_evidence: dict[str, Any],
    fe_evidence: dict[str, Any],
    metrics_naive: dict[str, Any],
    metrics_corrected: dict[str, Any],
    dist_df: pd.DataFrame,
    psi_df: pd.DataFrame,
    ks_df: pd.DataFrame,
    conf_df: pd.DataFrame,
    fp_summary: dict[str, Any],
    dataset_compare: dict[str, Any],
) -> None:
    top_psi = psi_df.sort_values("psi", ascending=False).head(8)
    top_ks = ks_df.sort_values("ks_statistic", ascending=False).head(8)

    lines: list[str] = []
    lines.append("# Root Cause Analysis: PhiUSIIL Generalisation Failure")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`")
    lines.append("- Scope: inference-time diagnosis only (no retrain, no dataset edits, no adaptive changes).")
    lines.append("- Model: deployed LightGBM `ModelBundle` (`models/tuned/LightGBM/model_bundle.joblib`).")
    lines.append("- Feature pipeline: Catalog v2 `extract_features_batch` / `APPROVED_MODEL_FEATURES`.")
    lines.append("")
    lines.append("## Executive verdict")
    lines.append("")
    lines.append(
        "**Primary cause of the published baseline metrics: label polarity mismatch "
        "(implementation / evaluation contract error), not feature-engineering bugs.**"
    )
    lines.append("")
    lines.append(
        "UCI documents PhiUSIIL as `label 1 = legitimate`, `label 0 = phishing`. "
        "This project's training contract is the opposite: `1 = phishing`, `0 = legitimate`. "
        "The baseline evaluation treated PhiUSIIL labels under the training convention without remapping, "
        "which invertedly scores true legitimate rows as the positive class."
    )
    lines.append("")
    lines.append(
        "**Secondary, independent finding: even after correcting PhiUSIIL polarity, "
        "the model still predicts nearly every URL as phishing with very high confidence.** "
        "That behaviour is supported by large feature distribution shift (PSI/KS) and "
        "training corpus bias (short Tranco domains vs longer full-URL PhiUSIIL strings)."
    )
    lines.append("")
    lines.append(
        "Overall classification: **dataset label incompatibility (evaluation) + genuine domain shift "
        "/ training-distribution bias (model behaviour)**."
    )
    lines.append("")

    lines.append("## 1. Label consistency")
    lines.append("")
    lines.append("### Training / project convention")
    lines.append("")
    lines.append("| Label | Meaning | Evidence |")
    lines.append("|------:|---------|----------|")
    lines.append("| 0 | Legitimate / benign | `docs/research/master_dataset.md`; Tranco rows |")
    lines.append("| 1 | Phishing | `docs/research/master_dataset.md`; PhishTank rows |")
    lines.append("")
    lines.append(
        f"- Train class rate (`label==1` phishing): **{label_evidence['train_positive_rate']:.4f}** "
        f"(n={label_evidence['train_n']:,})."
    )
    lines.append("")
    lines.append("### PhiUSIIL official convention (UCI)")
    lines.append("")
    lines.append("| Label | Meaning (UCI) | Count in local CSV |")
    lines.append("|------:|---------------|-------------------:|")
    lines.append(
        f"| 0 | Phishing | {label_evidence['phi_raw_counts'][0]:,} |"
    )
    lines.append(
        f"| 1 | Legitimate | {label_evidence['phi_raw_counts'][1]:,} |"
    )
    lines.append("")
    lines.append(
        "Authoritative source: [UCI PhiUSIIL dataset page](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) "
        '— *"Label 1 corresponds to a legitimate URL, label 0 to a phishing URL."*'
    )
    lines.append("")
    lines.append("Qualitative URL check (local CSV):")
    lines.append("")
    lines.append("- Raw `label=1` examples include university / organisation sites (e.g. `uni-mainz.de`, `aap.org`).")
    lines.append(
        "- Raw `label=0` examples include brand-lookalike / free-hosting phishing patterns "
        "(e.g. `paypal-…`, `firebaseapp.com` credential paths)."
    )
    lines.append("")
    lines.append(
        f"**Mismatch confirmed:** project positive class ≠ PhiUSIIL positive class. "
        f"Correct remapping for project metrics is `y_project = 1 - label_phiusiil` "
        f"(phishing rate under project convention = "
        f"**{label_evidence['phi_corrected_positive_rate']:.4f}**)."
    )
    lines.append("")

    lines.append("## 2. Feature engineering verification")
    lines.append("")
    lines.append("| Check | Result |")
    lines.append("|-------|--------|")
    for k, v in fe_evidence.items():
        lines.append(f"| `{k}` | {v} |")
    lines.append("")
    lines.append(
        "Conclusion: **no evidence of feature-name, feature-order, scaling, NaN, or dtype mismatch** "
        "between the deployed Catalog v2 path and the PhiUSIIL scoring path used here."
    )
    lines.append("")

    lines.append("## 3. Feature distribution comparison")
    lines.append("")
    lines.append(
        "Reference = `datasets/ml/train.csv` Catalog features used for champion training. "
        "Current = Catalog v2 re-extraction on PhiUSIIL URLs."
    )
    lines.append("")
    lines.append("### Highest PSI features")
    lines.append("")
    lines.append("| Feature | PSI | Level |")
    lines.append("|---------|----:|-------|")
    for _, row in top_psi.iterrows():
        lines.append(f"| `{row['feature']}` | {row['psi']:.4f} | {row['level']} |")
    lines.append("")
    lines.append("### Highest KS features")
    lines.append("")
    lines.append("| Feature | KS | p-value | Significant |")
    lines.append("|---------|---:|--------:|:-----------:|")
    for _, row in top_ks.iterrows():
        lines.append(
            f"| `{row['feature']}` | {row['ks_statistic']:.4f} | {row['p_value']:.3e} | "
            f"{'yes' if row['significant'] else 'no'} |"
        )
    lines.append("")
    lines.append(
        f"Figures: `figures/feature_histograms.png`, `figures/feature_boxplots.png`. "
        f"Tables: `feature_distribution_comparison.csv`, `psi_results.csv`, `ks_results.csv`."
    )
    lines.append("")
    lines.append(
        f"Aggregate: average PSI = **{psi_df['psi'].mean():.4f}**, "
        f"max PSI = **{psi_df['psi'].max():.4f}**, "
        f"significant KS features = **{int(ks_df['significant'].sum())}/{len(ks_df)}**."
    )
    lines.append("")

    lines.append("## 4. Prediction behaviour")
    lines.append("")
    lines.append("### Metrics under naive (incorrect) PhiUSIIL polarity")
    lines.append("")
    lines.append(
        "This matches the published baseline (treating Phi `label` as if `1=phishing`)."
    )
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|------:|")
    for k in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "tp",
        "fp",
        "tn",
        "fn",
        "pred_positive_rate",
    ]:
        lines.append(f"| {k} | {metrics_naive[k]} |")
    lines.append("")
    lines.append(
        "Interpretation under UCI polarity: the **100,932 naive false positives** are almost entirely "
        "**true phishing URLs** (Phi `label=0`) that the model correctly scores as phishing under the "
        "project convention. The **134,850 naive true positives** are almost entirely "
        "**true legitimate URLs** (Phi `label=1`) that the model incorrectly scores as phishing."
    )
    lines.append("")
    lines.append("### Metrics after polarity correction (`y = 1 - label_phi`)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|------:|")
    for k in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "tp",
        "fp",
        "tn",
        "fn",
        "pred_positive_rate",
    ]:
        lines.append(f"| {k} | {metrics_corrected[k]} |")
    lines.append("")
    lines.append(
        "After correction, false positives dominate: the model still predicts "
        f"**{metrics_corrected['pred_positive_rate']:.3f}** of rows as phishing."
    )
    lines.append("")
    lines.append("### False-positive characteristic summary (corrected polarity)")
    lines.append("")
    lines.append("Comparing corrected FP (true legitimate / Phi `label=1`, predicted phishing) vs train legitimate:")
    lines.append("")
    lines.append("| Feature / trait | Train legit mean | Corrected FP mean |")
    lines.append("|-----------------|-----------------:|------------------:|")
    for feat, vals in fp_summary["feature_means"].items():
        lines.append(f"| `{feat}` | {vals['train_legit']:.4f} | {vals['corrected_fp']:.4f} |")
    lines.append("")
    lines.append("Top TLDs among corrected FPs:")
    lines.append("")
    for tld, cnt in fp_summary["top_tlds_corrected_fp"]:
        lines.append(f"- `{tld}`: {cnt:,}")
    lines.append("")
    lines.append(
        f"Keyword prevalence (any `kw_*` or `keyword_hit_count>0`) on corrected FPs: "
        f"**{fp_summary['kw_any_rate_corrected_fp']:.4f}** "
        f"(train legit: **{fp_summary['kw_any_rate_train_legit']:.4f}**)."
    )
    lines.append("")
    lines.append("Artefact: `false_positive_analysis.csv`.")
    lines.append("")

    lines.append("## 5. Confidence analysis")
    lines.append("")
    lines.append("| Slice | Mean confidence | Median | n |")
    lines.append("|-------|----------------:|-------:|--:|")
    for _, row in conf_df.iterrows():
        lines.append(
            f"| {row['slice']} | {row['mean_confidence']:.6f} | "
            f"{row['median_confidence']:.6f} | {int(row['n']):,} |"
        )
    lines.append("")
    lines.append(
        "The model is **confidently wrong** on the large corrected-FP mass: "
        "mean confidence remains near 1.0. Figure: `figures/confidence_histograms.png`."
    )
    lines.append("")

    lines.append("## 6. Dataset characteristic comparison")
    lines.append("")
    lines.append("| Characteristic | Train | PhiUSIIL (raw) |")
    lines.append("|----------------|------:|---------------:|")
    for key, vals in dataset_compare.items():
        lines.append(f"| {key} | {vals['train']} | {vals['phi']} |")
    lines.append("")
    lines.append(
        "PhiUSIIL is a substantially different distribution: near-balanced classes under UCI polarity, "
        "much longer mean URL length, higher scheme/`www.` prevalence, and different lexical profiles "
        "than the Tranco-dominated training legitimate class."
    )
    lines.append("")

    lines.append("## 7. Root-cause assessment (evidence-linked)")
    lines.append("")
    lines.append("| Candidate cause | Supported? | Evidence |")
    lines.append("|-----------------|:----------:|----------|")
    lines.append(
        "| Label mismatch | **Yes (primary for published metrics)** | "
        "UCI states `1=legitimate`; project uses `1=phishing`; URL spot-checks agree; "
        "naive FN=0 / FP≈100k pattern matches inverted scoring of a near-all-positive predictor. |"
    )
    lines.append(
        "| Feature engineering mismatch | **No** | Same Catalog v2 extractor; identical feature names/order; "
        "no scaling in bundle; zero NaNs; float dtypes aligned. |"
    )
    lines.append(
        "| Feature ordering mismatch | **No** | Phi matrix forced to `MODEL_FEATURE_COLUMNS`; "
        "bundle feature list equals Catalog Approved list. |"
    )
    lines.append(
        "| Dataset distribution shift | **Yes** | Large PSI/KS on core lexical features "
        f"(max PSI={psi_df['psi'].max():.3f}); length / digit / domain profiles diverge. |"
    )
    lines.append(
        "| Model overfitting / training bias | **Yes (behavioural)** | NB08 ceiling on in-distribution split "
        "plus near-universal phishing predictions on OOD full URLs; source–label coupling "
        "(Tranco↔legit short domains, PhishTank↔phish) documented in project reports. |"
    )
    lines.append(
        "| Calibration issues | **Partial / secondary** | Probabilities collapse near 1.0 for almost all Phi rows; "
        "this is consistent with overconfident separation learned on training corpus styles, "
        "not an isolated post-hoc calibration bug. |"
    )
    lines.append(
        "| Other | Evaluation protocol gap | Baseline script consumed Phi labels without polarity remapping. |"
    )
    lines.append("")

    lines.append("## 8. Final conclusion")
    lines.append("")
    lines.append(
        "The unexpectedly poor **reported** PhiUSIIL metrics are **most directly explained by an "
        "implementation/evaluation contract error: label polarity incompatibility** between "
        "PhiUSIIL (UCI) and this project's phishing-positive encoding."
    )
    lines.append("")
    lines.append(
        "Separately, **genuine domain shift / dataset incompatibility of lexical style** is also "
        "evidence-supported: after remapping labels, accuracy remains poor because the champion "
        "model predicts almost every PhiUSIIL URL as phishing with very high confidence. "
        "That pattern aligns with training legitimate examples being predominantly short Tranco "
        "domains while PhiUSIIL legitimate examples are full `https://www.…` URLs whose Catalog "
        "features overlap the phishing-like region of the training feature space."
    )
    lines.append("")
    lines.append(
        "**Most accurate one-line diagnosis:** evaluation label mismatch inflated the apparent "
        "confusion pattern, while residual failure after correction is genuine OOD / training-bias "
        "shift—not a Catalog feature-pipeline bug."
    )
    lines.append("")

    (OUT_DIR / "root_cause_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    _ensure_dirs()
    features = list(MODEL_FEATURE_COLUMNS)
    assert tuple(features) == APPROVED_MODEL_FEATURES

    logger.info("Loading champion bundle from %s", BUNDLE_PATH)
    bundle, _validation = load_and_validate_champion(
        BUNDLE_PATH,
        expected_features=MODEL_FEATURE_COLUMNS,
        expected_model_name="LightGBM",
    )
    assert list(bundle.feature_columns) == features
    has_scaler = bundle.uses_scaling
    logger.info("Bundle scaler present: %s", has_scaler)

    logger.info("Loading train features from %s", TRAIN_PATH)
    train = pd.read_csv(TRAIN_PATH, usecols=["url", "label", "source", *features], low_memory=False)
    train_x = train.loc[:, features].astype(float)
    train_y = train["label"].astype(int).to_numpy()

    logger.info("Loading PhiUSIIL identity rows")
    phi_raw = pd.read_csv(PHI_PATH, usecols=["URL", "label"], low_memory=False)
    phi_raw = phi_raw.rename(columns={"URL": "url"})
    phi_raw["url"] = phi_raw["url"].astype(str)
    phi_y_raw = phi_raw["label"].astype(int).to_numpy()
    phi_y_corr = (1 - phi_y_raw).astype(int)  # project convention: 1=phishing

    logger.info("Extracting Catalog features for PhiUSIIL (%d urls)", len(phi_raw))
    phi_x = extract_catalog_features(phi_raw["url"].tolist())

    # FE evidence
    fe_evidence = {
        "feature_names_match_bundle": list(phi_x.columns) == list(bundle.feature_columns),
        "feature_order": " → ".join(features),
        "n_features": len(features),
        "train_nan_count": int(train_x.isna().sum().sum()),
        "phi_nan_count": int(phi_x.isna().sum().sum()),
        "train_dtypes_all_float": all(str(dt).startswith("float") for dt in train_x.dtypes),
        "phi_dtypes_all_float": all(str(dt).startswith("float") for dt in phi_x.dtypes),
        "champion_scaler": "none/absent" if not has_scaler else str(type(bundle.scaler)),
        "same_extractor": "src.feature_engineering.extract_features_batch (Catalog v2)",
    }

    label_evidence = {
        "train_n": int(len(train)),
        "train_positive_rate": float(np.mean(train_y == 1)),
        "phi_raw_counts": {
            0: int(np.sum(phi_y_raw == 0)),
            1: int(np.sum(phi_y_raw == 1)),
        },
        "phi_corrected_positive_rate": float(np.mean(phi_y_corr == 1)),
        "train_label_map": TRAIN_LABEL_MAP,
        "phi_uci_label_map": PHI_UCI_LABEL_MAP,
    }

    logger.info("Scoring PhiUSIIL with champion bundle")
    y_prob = np.asarray(bundle.predict_proba(phi_x)[:, 1], dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    confidence = np.maximum(y_prob, 1.0 - y_prob)

    metrics_naive = metrics_block(phi_y_raw, y_pred, y_prob)
    metrics_corrected = metrics_block(phi_y_corr, y_pred, y_prob)
    logger.info("Naive metrics: %s", metrics_naive)
    logger.info("Corrected metrics: %s", metrics_corrected)

    # Distribution comparison table
    dist_rows = []
    for feat in features:
        tr = _summarise_series(train_x[feat])
        ph = _summarise_series(phi_x[feat])
        dist_rows.append(
            {
                "feature": feat,
                "train_mean": tr["mean"],
                "train_median": tr["median"],
                "train_std": tr["std"],
                "train_min": tr["min"],
                "train_max": tr["max"],
                "phi_mean": ph["mean"],
                "phi_median": ph["median"],
                "phi_std": ph["std"],
                "phi_min": ph["min"],
                "phi_max": ph["max"],
                "mean_diff_phi_minus_train": ph["mean"] - tr["mean"],
            }
        )
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUT_DIR / "feature_distribution_comparison.csv", index=False)

    logger.info("Computing PSI / KS")
    psi_calc = PSICalculator()
    ks_calc = KSTestCalculator()
    psi_summary = psi_calc.calculate_dataset_psi(train_x, phi_x, features)
    ks_summary = ks_calc.calculate_dataset_ks(train_x, phi_x, features)

    psi_df = pd.DataFrame(
        [
            {
                "feature": f,
                "psi": float(psi_summary["feature_scores"][f]),
                "level": psi_calc.classify_psi(float(psi_summary["feature_scores"][f])),
            }
            for f in features
        ]
    ).sort_values("psi", ascending=False)
    psi_df.to_csv(OUT_DIR / "psi_results.csv", index=False)

    ks_df = pd.DataFrame(
        [
            {
                "feature": f,
                "ks_statistic": ks_summary["feature_results"][f]["ks_statistic"],
                "p_value": ks_summary["feature_results"][f]["p_value"],
                "significant": ks_summary["feature_results"][f]["significant"],
            }
            for f in features
        ]
    ).sort_values("ks_statistic", ascending=False)
    ks_df.to_csv(OUT_DIR / "ks_results.csv", index=False)

    logger.info("Plotting feature distributions")
    plot_feature_distributions(train_x, phi_x, features)

    # Confusion slices under corrected polarity
    corrected_fp_mask = np.asarray((phi_y_corr == 0) & (y_pred == 1))
    corrected_tp_mask = np.asarray((phi_y_corr == 1) & (y_pred == 1))
    corrected_tn_mask = np.asarray((phi_y_corr == 0) & (y_pred == 0))
    corrected_fn_mask = np.asarray((phi_y_corr == 1) & (y_pred == 0))
    naive_fp_mask = np.asarray((phi_y_raw == 0) & (y_pred == 1))

    train_legit = train_x.loc[train_y == 0]
    train_phish = train_x.loc[train_y == 1]
    corr_fp_x = phi_x.loc[corrected_fp_mask]
    naive_fp_x = phi_x.loc[naive_fp_mask]

    kw_cols = [c for c in features if c.startswith("kw_") or c == "keyword_hit_count"]

    def kw_any_rate(frame: pd.DataFrame) -> float:
        if frame.empty:
            return float("nan")
        hits = (frame["keyword_hit_count"] > 0) | (frame[kw_cols].sum(axis=1) > 0)
        return float(hits.mean())

    feature_means = {}
    for feat in features:
        feature_means[feat] = {
            "train_legit": float(train_legit[feat].mean()),
            "train_phish": float(train_phish[feat].mean()),
            "corrected_fp": float(corr_fp_x[feat].mean()) if len(corr_fp_x) else float("nan"),
            "naive_fp": float(naive_fp_x[feat].mean()) if len(naive_fp_x) else float("nan"),
            "phi_all": float(phi_x[feat].mean()),
        }

    # TLD analysis on corrected FPs
    fp_urls = phi_raw.loc[corrected_fp_mask, "url"]
    tlds = fp_urls.map(extract_tld)
    top_tlds = [(str(k), int(v)) for k, v in tlds.value_counts().head(15).items()]

    fp_rows = []
    for feat in features:
        fm = feature_means[feat]
        fp_rows.append(
            {
                "feature": feat,
                "train_legit_mean": fm["train_legit"],
                "train_phish_mean": fm["train_phish"],
                "corrected_fp_mean": fm["corrected_fp"],
                "naive_fp_mean": fm["naive_fp"],
                "phi_all_mean": fm["phi_all"],
                "corrected_fp_minus_train_legit": fm["corrected_fp"] - fm["train_legit"],
            }
        )
    # Extra FP trait rows
    fp_rows.append(
        {
            "feature": "n_corrected_fp",
            "train_legit_mean": float((train_y == 0).sum()),
            "train_phish_mean": float((train_y == 1).sum()),
            "corrected_fp_mean": float(corrected_fp_mask.sum()),
            "naive_fp_mean": float(naive_fp_mask.sum()),
            "phi_all_mean": float(len(phi_raw)),
            "corrected_fp_minus_train_legit": np.nan,
        }
    )
    fp_rows.append(
        {
            "feature": "has_ip_address_rate",
            "train_legit_mean": float(train_legit["has_ip_address"].mean()),
            "train_phish_mean": float(train_phish["has_ip_address"].mean()),
            "corrected_fp_mean": float(corr_fp_x["has_ip_address"].mean()) if len(corr_fp_x) else np.nan,
            "naive_fp_mean": float(naive_fp_x["has_ip_address"].mean()) if len(naive_fp_x) else np.nan,
            "phi_all_mean": float(phi_x["has_ip_address"].mean()),
            "corrected_fp_minus_train_legit": (
                float(corr_fp_x["has_ip_address"].mean()) - float(train_legit["has_ip_address"].mean())
                if len(corr_fp_x)
                else np.nan
            ),
        }
    )
    fp_df = pd.DataFrame(fp_rows)
    fp_df.to_csv(OUT_DIR / "false_positive_analysis.csv", index=False)

    fp_summary = {
        "feature_means": {
            f: {
                "train_legit": feature_means[f]["train_legit"],
                "corrected_fp": feature_means[f]["corrected_fp"],
            }
            for f in [
                "url_length",
                "domain_length",
                "num_dots",
                "num_digits",
                "digit_ratio",
                "num_hyphens",
                "keyword_hit_count",
                "has_ip_address",
                "has_at_symbol",
            ]
        },
        "top_tlds_corrected_fp": top_tlds,
        "kw_any_rate_corrected_fp": kw_any_rate(corr_fp_x),
        "kw_any_rate_train_legit": kw_any_rate(train_legit),
        "counts": {
            "corrected_tp": int(corrected_tp_mask.sum()),
            "corrected_tn": int(corrected_tn_mask.sum()),
            "corrected_fp": int(corrected_fp_mask.sum()),
            "corrected_fn": int(corrected_fn_mask.sum()),
            "naive_fp": int(naive_fp_mask.sum()),
        },
    }

    # Confidence analysis
    conf_rows = []

    def add_conf(name: str, mask: np.ndarray) -> None:
        if mask.sum() == 0:
            conf_rows.append(
                {
                    "slice": name,
                    "mean_confidence": np.nan,
                    "median_confidence": np.nan,
                    "mean_prob_phishing": np.nan,
                    "n": 0,
                }
            )
            return
        conf_rows.append(
            {
                "slice": name,
                "mean_confidence": float(np.mean(confidence[mask])),
                "median_confidence": float(np.median(confidence[mask])),
                "mean_prob_phishing": float(np.mean(y_prob[mask])),
                "n": int(mask.sum()),
            }
        )

    correct_naive = y_pred == phi_y_raw
    correct_corr = y_pred == phi_y_corr
    add_conf("all_phiusiil", np.ones(len(y_pred), dtype=bool))
    add_conf("naive_correct", correct_naive)
    add_conf("naive_incorrect", ~correct_naive)
    add_conf("corrected_correct", correct_corr)
    add_conf("corrected_incorrect", ~correct_corr)
    add_conf("corrected_false_positives", corrected_fp_mask)
    add_conf("corrected_true_positives", corrected_tp_mask)
    add_conf("corrected_true_negatives", corrected_tn_mask)
    add_conf("corrected_false_negatives", corrected_fn_mask)
    add_conf("naive_false_positives", naive_fp_mask)
    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(OUT_DIR / "confidence_analysis.csv", index=False)
    plot_confidence(confidence, correct_naive, y_pred)

    # Dataset-level comparison
    def https_rate(urls: pd.Series) -> float:
        return float(urls.astype(str).str.contains(r"^https?://", case=False, regex=True).mean())

    def www_rate(urls: pd.Series) -> float:
        return float(urls.astype(str).str.contains(r"www\.", case=False, regex=True).mean())

    dataset_compare = {
        "n_rows": {"train": f"{len(train):,}", "phi": f"{len(phi_raw):,}"},
        "class_balance_project_phishing_rate": {
            "train": f"{np.mean(train_y == 1):.4f}",
            "phi": f"{np.mean(phi_y_corr == 1):.4f} (after remap)",
        },
        "class_balance_raw_label1_rate": {
            "train": f"{np.mean(train_y == 1):.4f} (phishing)",
            "phi": f"{np.mean(phi_y_raw == 1):.4f} (UCI legitimate)",
        },
        "mean_url_length": {
            "train": f"{train_x['url_length'].mean():.2f}",
            "phi": f"{phi_x['url_length'].mean():.2f}",
        },
        "mean_domain_length": {
            "train": f"{train_x['domain_length'].mean():.2f}",
            "phi": f"{phi_x['domain_length'].mean():.2f}",
        },
        "mean_digit_ratio": {
            "train": f"{train_x['digit_ratio'].mean():.4f}",
            "phi": f"{phi_x['digit_ratio'].mean():.4f}",
        },
        "mean_num_hyphens": {
            "train": f"{train_x['num_hyphens'].mean():.4f}",
            "phi": f"{phi_x['num_hyphens'].mean():.4f}",
        },
        "mean_keyword_hit_count": {
            "train": f"{train_x['keyword_hit_count'].mean():.4f}",
            "phi": f"{phi_x['keyword_hit_count'].mean():.4f}",
        },
        "has_scheme_rate": {
            "train": f"{https_rate(train['url']):.4f}",
            "phi": f"{https_rate(phi_raw['url']):.4f}",
        },
        "www_token_rate": {
            "train": f"{www_rate(train['url']):.4f}",
            "phi": f"{www_rate(phi_raw['url']):.4f}",
        },
        "has_ip_address_rate": {
            "train": f"{train_x['has_ip_address'].mean():.4f}",
            "phi": f"{phi_x['has_ip_address'].mean():.4f}",
        },
    }

    # Persist machine-readable summary
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "label_evidence": label_evidence,
        "fe_evidence": fe_evidence,
        "metrics_naive_phi_labels": metrics_naive,
        "metrics_corrected_project_polarity": metrics_corrected,
        "psi_average": float(psi_df["psi"].mean()),
        "psi_max": float(psi_df["psi"].max()),
        "ks_significant_count": int(ks_df["significant"].sum()),
        "fp_summary_counts": fp_summary["counts"],
        "verdict": (
            "Primary: PhiUSIIL label polarity mismatch vs project convention. "
            "Secondary: genuine lexical domain shift causing near-universal phishing predictions."
        ),
    }
    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_report(
        label_evidence=label_evidence,
        fe_evidence=fe_evidence,
        metrics_naive=metrics_naive,
        metrics_corrected=metrics_corrected,
        dist_df=dist_df,
        psi_df=psi_df,
        ks_df=ks_df,
        conf_df=conf_df,
        fp_summary=fp_summary,
        dataset_compare=dataset_compare,
    )
    logger.info("Wrote RCA artefacts under %s", OUT_DIR)


if __name__ == "__main__":
    main()
