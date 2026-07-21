"""Pre-adaptive PhiUSIIL baseline evaluation (inference only).

Loads the FE v2 champion ``ModelBundle``, extracts Catalog features from
PhiUSIIL URLs via the shared FE layer (canonicalization on by default),
scores the external set under **project label polarity**, and writes reports
under ``reports/phiusiil_baseline/``.

Label contract
    UCI PhiUSIIL: ``1 = legitimate``, ``0 = phishing``.
    Project: ``1 = phishing``, ``0 = legitimate``.
    Official metrics use ``y_project = 1 - label_phi``.

Does not retrain, adapt, or use PhiUSIIL vendor features.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
)

from src.feature_engineering import extract_features_batch
from src.ml.constants import (
    CHAMPION_BUNDLE_PATH,
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    MODEL_FEATURE_COLUMNS,
    POSITIVE_LABEL,
)
from src.ml.evaluation import load_and_validate_champion
from src.ml.metrics import evaluate_binary_classification

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "raw" / "urls" / "PhiUSIIL_Phishing_URL_Dataset.csv"
BUNDLE_PATH = CHAMPION_BUNDLE_PATH
OUT_DIR = ROOT / "reports" / "phiusiil_baseline"
FIG_DIR = OUT_DIR / "figures"
NB08_METRICS = ROOT / "reports" / "evaluation" / "evaluation_metrics.json"
CHUNK_SIZE = 5_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("phiusiil_baseline")


def _ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_phiusiil_identity(path: Path) -> pd.DataFrame:
    """Load URL + label only; keep raw UCI label and project-polarity label."""
    frame = pd.read_csv(path, usecols=["URL", "label"], low_memory=False)
    frame = frame.rename(columns={"URL": "url", "label": "label_uci"})
    frame["url"] = frame["url"].astype(str)
    frame["label_uci"] = frame["label_uci"].astype(int)
    if set(frame["label_uci"].unique()) - {0, 1}:
        raise ValueError(f"Unexpected labels: {sorted(frame['label_uci'].unique())}")
    # UCI: 1=legitimate, 0=phishing → project: 1=phishing, 0=legitimate
    frame["label"] = (1 - frame["label_uci"]).astype(int)
    return frame.reset_index(drop=True)


def extract_catalog_features(urls: list[str]) -> pd.DataFrame:
    """Extract Catalog FE v2 features in chunks with progress logging."""
    parts: list[pd.DataFrame] = []
    total = len(urls)
    started = time.perf_counter()
    for start in range(0, total, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total)
        chunk = urls[start:end]
        features = extract_features_batch(chunk, validate=False, canonicalize=True)
        features = features.astype(float)
        parts.append(features)
        elapsed = time.perf_counter() - started
        rate = end / elapsed if elapsed > 0 else 0.0
        logger.info(
            "FE progress %d/%d (%.1f%%) | %.0f urls/s | canonicalize=True",
            end,
            total,
            100.0 * end / total,
            rate,
        )
    matrix = pd.concat(parts, ignore_index=True)
    return matrix.loc[:, list(MODEL_FEATURE_COLUMNS)]


def plot_figures(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    confidence: np.ndarray,
    correct: np.ndarray,
    model_name: str,
) -> dict[str, str]:
    paths: dict[str, str] = {}

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=["legitimate (0)", "phishing (1)"],
        cmap="Blues",
        ax=ax,
        colorbar=True,
    )
    ax.set_title(f"PhiUSIIL FE v2 Baseline — Confusion Matrix ({model_name})")
    fig.tight_layout()
    cm_path = FIG_DIR / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)
    paths["confusion_matrix"] = str(cm_path)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    RocCurveDisplay.from_predictions(y_true, y_prob, name=model_name, ax=ax)
    ax.set_title(f"PhiUSIIL FE v2 Baseline — ROC Curve ({model_name})")
    fig.tight_layout()
    roc_path = FIG_DIR / "roc_curve.png"
    fig.savefig(roc_path, dpi=160)
    plt.close(fig)
    paths["roc_curve"] = str(roc_path)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, name=model_name, ax=ax)
    ax.set_title(f"PhiUSIIL FE v2 Baseline — PR Curve ({model_name})")
    fig.tight_layout()
    pr_path = FIG_DIR / "pr_curve.png"
    fig.savefig(pr_path, dpi=160)
    plt.close(fig)
    paths["pr_curve"] = str(pr_path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    axes[0].hist(confidence[correct], bins=30, color="#2a9d8f", alpha=0.85)
    axes[0].set_title("Confidence — correct")
    axes[0].set_xlabel("confidence")
    axes[1].hist(confidence[~correct], bins=30, color="#e76f51", alpha=0.85)
    axes[1].set_title("Confidence — incorrect")
    axes[1].set_xlabel("confidence")
    fig.suptitle(f"PhiUSIIL FE v2 Baseline — Confidence ({model_name})")
    fig.tight_layout()
    conf_path = FIG_DIR / "confidence_histograms.png"
    fig.savefig(conf_path, dpi=160)
    plt.close(fig)
    paths["confidence_histograms"] = str(conf_path)

    return paths


def write_markdown_report(payload: dict[str, Any]) -> Path:
    path = OUT_DIR / "evaluation_report.md"
    metrics = payload["metrics"]
    nb08 = payload.get("notebook08_comparison") or {}
    text = f"""# PhiUSIIL External Baseline (FE v2)

**Date (UTC):** {payload["created_at_utc"]}  
**Model:** {payload["model_name"]} (`{payload["bundle_path"]}`)  
**FE contract:** `{payload["feature_engineering_contract"]}` / matrix `{payload["feature_matrix_version"]}`  
**Dataset:** PhiUSIIL (`URL`→`url`; Catalog FE only; no vendor features)  
**Label polarity:** UCI remapped via `y_project = 1 - label_uci` (project: 1=phishing)  
**Samples:** {payload["n_samples"]:,}

## Metrics

| Metric | PhiUSIIL (FE v2, corrected polarity) | Notebook 08 test (FE v2) |
|--------|-------------------------------------:|-------------------------:|
| Accuracy | {metrics["accuracy"]:.6f} | {nb08.get("accuracy", float("nan")):.6f} |
| Precision | {metrics["precision"]:.6f} | {nb08.get("precision", float("nan")):.6f} |
| Recall | {metrics["recall"]:.6f} | {nb08.get("recall", float("nan")):.6f} |
| F1 | {metrics["f1"]:.6f} | {nb08.get("f1", float("nan")):.6f} |
| ROC-AUC | {metrics["roc_auc"]:.6f} | {nb08.get("roc_auc", float("nan")):.6f} |
| PR-AUC | {metrics["pr_auc"]:.6f} | {nb08.get("pr_auc", float("nan")):.6f} |
| FP | {metrics["false_positive"]:,} | {nb08.get("false_positive", "n/a")} |
| FN | {metrics["false_negative"]:,} | {nb08.get("false_negative", "n/a")} |

## Confidence

- Mean confidence (all): {metrics["mean_confidence"]:.6f}
- Mean confidence (correct): {metrics["mean_confidence_correct"]:.6f}
- Mean confidence (incorrect): {metrics["mean_confidence_incorrect"]:.6f}

## Research answers

1. **Generalization to PhiUSIIL (FE v2 + polarity remap):** F1 = {metrics["f1"]:.4f} vs Notebook 08 test F1 = {nb08.get("f1", float("nan")):.4f}.

2. **Absolute F1 drop vs NB08:** {payload.get("f1_drop_vs_notebook08")} ; accuracy drop = {(nb08.get("accuracy") or 0) - metrics["accuracy"]:.6f}.

3. **Measurable external gap?** {"Yes" if metrics["f1"] < 0.95 else "Limited"} — residual shift remains after canonicalization.

4. **Adaptive suitability?** Suitable as a polarity-correct external/OOD stream for NB09, without silent train contamination.

## Artefacts

- `baseline_metrics.json`
- `classification_report.csv`
- `confusion_matrix.csv`
- `prediction_results.csv`
- `figures/`
"""
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    _ensure_dirs()
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(BUNDLE_PATH)

    logger.info("Loading champion bundle from %s", BUNDLE_PATH)
    bundle, validation = load_and_validate_champion(
        BUNDLE_PATH,
        expected_features=MODEL_FEATURE_COLUMNS,
        expected_model_name=None,
    )
    if list(bundle.feature_columns) != list(MODEL_FEATURE_COLUMNS):
        raise RuntimeError("Bundle feature order does not match Catalog v2 contract.")

    logger.info("Loading PhiUSIIL identity columns from %s", DATA_PATH)
    identity = load_phiusiil_identity(DATA_PATH)
    urls = identity["url"].tolist()
    y_true = identity["label"].to_numpy(dtype=int)
    logger.info(
        "Polarity remap applied | phishing_rate_project=%.4f | n=%d",
        float(np.mean(y_true == 1)),
        len(y_true),
    )

    logger.info(
        "Extracting FE v2 features (canonicalize=True) for %d URLs...",
        len(urls),
    )
    fe_started = time.perf_counter()
    X = extract_catalog_features(urls)
    fe_seconds = time.perf_counter() - fe_started
    if list(X.columns) != list(bundle.feature_columns):
        raise RuntimeError("Extracted feature order mismatch vs deployed bundle.")

    logger.info("Running inference with %s...", bundle.model_name)
    infer_started = time.perf_counter()
    proba = bundle.predict_proba(X)
    y_prob = np.asarray(proba[:, 1], dtype=float).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    infer_seconds = time.perf_counter() - infer_started

    confidence = np.maximum(y_prob, 1.0 - y_prob)
    correct = y_true == y_pred
    metrics = evaluate_binary_classification(
        y_true,
        y_pred,
        y_prob=y_prob,
        positive_label=POSITIVE_LABEL,
        threshold=0.5,
    )

    mean_conf = float(np.mean(confidence))
    mean_conf_correct = float(np.mean(confidence[correct])) if correct.any() else float("nan")
    mean_conf_incorrect = (
        float(np.mean(confidence[~correct])) if (~correct).any() else float("nan")
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["legitimate", "phishing"],
        output_dict=True,
        zero_division=0,
    )
    report_frame = pd.DataFrame(report_dict).T.reset_index(names="label")
    cm_frame = pd.DataFrame(
        cm,
        index=["true_0", "true_1"],
        columns=["pred_0", "pred_1"],
    )

    predictions = pd.DataFrame(
        {
            "URL": identity["url"].to_numpy(),
            "True Label (UCI raw)": identity["label_uci"].to_numpy(),
            "True Label (project)": y_true,
            "Predicted Label": y_pred,
            "Prediction Probability": y_prob,
            "Confidence Score": confidence,
        }
    )

    figure_paths = plot_figures(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        confidence=confidence,
        correct=correct,
        model_name=bundle.model_name,
    )

    nb08_compare: dict[str, Any] = {}
    if NB08_METRICS.exists():
        nb08_payload = json.loads(NB08_METRICS.read_text(encoding="utf-8"))
        nb08_metrics = nb08_payload.get("metrics", {})
        nb08_compare = {
            "accuracy": nb08_metrics.get("accuracy"),
            "precision": nb08_metrics.get("precision"),
            "recall": nb08_metrics.get("recall"),
            "f1": nb08_metrics.get("f1"),
            "roc_auc": nb08_metrics.get("roc_auc"),
            "pr_auc": nb08_metrics.get("pr_auc"),
            "false_positive": nb08_metrics.get("false_positive"),
            "false_negative": nb08_metrics.get("false_negative"),
            "n_test": nb08_payload.get("experiment", {}).get("n_test"),
        }

    payload: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "phiusiil_external_baseline_fe_v2",
        "adaptive_learning": False,
        "retraining": False,
        "vendor_features_used": False,
        "feature_source": "Catalog extract_features_batch (canonicalize=True)",
        "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
        "feature_matrix_version": FEATURE_MATRIX_VERSION,
        "label_polarity": {
            "uci": {0: "phishing", 1: "legitimate"},
            "project": {0: "legitimate", 1: "phishing"},
            "remap": "y_project = 1 - label_uci",
        },
        "bundle_path": str(BUNDLE_PATH),
        "model_name": bundle.model_name,
        "bundle_validation": validation,
        "dataset_path": str(DATA_PATH),
        "n_samples": int(len(identity)),
        "feature_columns": list(bundle.feature_columns),
        "threshold": 0.5,
        "feature_extraction_seconds": fe_seconds,
        "inference_seconds": infer_seconds,
        "metrics": {
            "accuracy": metrics.accuracy,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
            "roc_auc": metrics.roc_auc,
            "pr_auc": metrics.pr_auc,
            "false_positive": int(metrics.false_positive),
            "false_negative": int(metrics.false_negative),
            "true_positive": int(metrics.true_positive),
            "true_negative": int(metrics.true_negative),
            "mean_confidence": mean_conf,
            "mean_confidence_correct": mean_conf_correct,
            "mean_confidence_incorrect": mean_conf_incorrect,
            "confusion_matrix": cm.tolist(),
        },
        "notebook08_comparison": nb08_compare,
        "f1_drop_vs_notebook08": (
            None
            if nb08_compare.get("f1") is None
            else float(nb08_compare["f1"]) - float(metrics.f1)
        ),
        "figures": figure_paths,
        "notes": [
            "Supersedes the naive-polarity FE v1 LightGBM baseline report.",
            "Compare against v11 canonicalize experiment for continuity.",
        ],
    }

    (OUT_DIR / "baseline_metrics.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    report_frame.to_csv(OUT_DIR / "classification_report.csv", index=False)
    cm_frame.to_csv(OUT_DIR / "confusion_matrix.csv")
    predictions.to_csv(OUT_DIR / "prediction_results.csv", index=False)
    md_path = write_markdown_report(payload)

    logger.info("Wrote metrics -> %s", OUT_DIR / "baseline_metrics.json")
    logger.info("Wrote report  -> %s", md_path)
    logger.info(
        "PhiUSIIL FE v2 baseline | model=%s | n=%d | f1=%.6f | acc=%.6f | "
        "roc_auc=%.6f | fp=%d | fn=%d",
        bundle.model_name,
        len(identity),
        metrics.f1,
        metrics.accuracy,
        metrics.roc_auc if metrics.roc_auc is not None else float("nan"),
        metrics.false_positive,
        metrics.false_negative,
    )


if __name__ == "__main__":
    main()
