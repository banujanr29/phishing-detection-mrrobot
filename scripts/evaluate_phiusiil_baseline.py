"""Pre-adaptive PhiUSIIL baseline evaluation (inference only).

Loads the deployed LightGBM ModelBundle, extracts Catalog v2 features from
PhiUSIIL URLs, scores the external set, and writes reports under
``reports/phiusiil_baseline/``.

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
from src.ml.constants import MODEL_FEATURE_COLUMNS, POSITIVE_LABEL, TUNED_MODEL_DIR
from src.ml.evaluation import load_and_validate_champion
from src.ml.metrics import evaluate_binary_classification

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "raw" / "urls" / "PhiUSIIL_Phishing_URL_Dataset.csv"
BUNDLE_PATH = TUNED_MODEL_DIR / "LightGBM" / "model_bundle.joblib"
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
    """Load URL + label only and rename to pipeline contract."""
    frame = pd.read_csv(path, usecols=["URL", "label"], low_memory=False)
    frame = frame.rename(columns={"URL": "url"})
    frame["url"] = frame["url"].astype(str)
    frame["label"] = frame["label"].astype(int)
    if set(frame["label"].unique()) - {0, 1}:
        raise ValueError(f"Unexpected labels: {sorted(frame['label'].unique())}")
    return frame.reset_index(drop=True)


def extract_catalog_features(urls: list[str]) -> pd.DataFrame:
    """Extract Catalog v2 features in chunks with progress logging."""
    parts: list[pd.DataFrame] = []
    total = len(urls)
    started = time.perf_counter()
    for start in range(0, total, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total)
        chunk = urls[start:end]
        features = extract_features_batch(chunk, validate=False)
        # Force numeric dtypes expected by ModelBundle.transform
        features = features.astype(float)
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
    # Enforce deployed feature order exactly.
    return matrix.loc[:, list(MODEL_FEATURE_COLUMNS)]


def plot_figures(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    confidence: np.ndarray,
    correct: np.ndarray,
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
    ax.set_title("PhiUSIIL Baseline — Confusion Matrix")
    fig.tight_layout()
    cm_path = FIG_DIR / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)
    paths["confusion_matrix"] = str(cm_path)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    RocCurveDisplay.from_predictions(y_true, y_prob, name="LightGBM", ax=ax)
    ax.set_title("PhiUSIIL Baseline — ROC Curve")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    roc_path = FIG_DIR / "roc_curve.png"
    fig.savefig(roc_path, dpi=160)
    plt.close(fig)
    paths["roc_curve"] = str(roc_path)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, name="LightGBM", ax=ax)
    ax.set_title("PhiUSIIL Baseline — Precision-Recall Curve")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    pr_path = FIG_DIR / "pr_curve.png"
    fig.savefig(pr_path, dpi=160)
    plt.close(fig)
    paths["pr_curve"] = str(pr_path)

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.hist(confidence, bins=40, color="#2F4F4F", edgecolor="white")
    ax.set_title("PhiUSIIL Baseline — Prediction Confidence")
    ax.set_xlabel("Confidence = max(p, 1-p)")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    conf_path = FIG_DIR / "confidence_histogram.png"
    fig.savefig(conf_path, dpi=160)
    plt.close(fig)
    paths["confidence_histogram"] = str(conf_path)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.hist(
        confidence[correct],
        bins=40,
        alpha=0.75,
        label="Correct",
        color="#2E7D32",
        edgecolor="white",
    )
    ax.hist(
        confidence[~correct],
        bins=40,
        alpha=0.75,
        label="Incorrect",
        color="#C62828",
        edgecolor="white",
    )
    ax.set_title("PhiUSIIL Baseline — Confidence: Correct vs Incorrect")
    ax.set_xlabel("Confidence = max(p, 1-p)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    split_path = FIG_DIR / "confidence_correct_vs_incorrect.png"
    fig.savefig(split_path, dpi=160)
    plt.close(fig)
    paths["confidence_correct_vs_incorrect"] = str(split_path)
    return paths


def write_markdown_report(payload: dict[str, Any]) -> Path:
    nb08 = payload.get("notebook08_comparison", {})
    metrics = payload["metrics"]
    path = OUT_DIR / "evaluation_report.md"
    text = f"""# PhiUSIIL Pre-Adaptive Baseline Evaluation

**Date (UTC):** {payload["created_at_utc"]}  
**Model:** {payload["model_name"]} (`{payload["bundle_path"]}`)  
**Dataset:** PhiUSIIL (`URL`→`url`, `label` only; Catalog v2 FE; no vendor features)  
**Samples:** {payload["n_samples"]:,}

## Metrics

| Metric | PhiUSIIL baseline | Notebook 08 test |
|--------|------------------:|-----------------:|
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

1. **Generalization to PhiUSIIL:** F1 = {metrics["f1"]:.4f} on an external dataset vs perfect in-domain test performance indicates {"strong" if metrics["f1"] >= 0.9 else "partial" if metrics["f1"] >= 0.7 else "weak"} transfer under Catalog v2 features alone.

2. **Comparison with Notebook 08:** Absolute F1 drop = {nb08.get("f1", 1.0) - metrics["f1"]:.6f}; accuracy drop = {nb08.get("accuracy", 1.0) - metrics["accuracy"]:.6f}.

3. **Measurable degradation?** {"Yes" if metrics["f1"] < 0.999 else "No / negligible"} — external performance is materially below the frozen in-domain ceiling.

4. **Domain-shift evidence?** {"Yes" if metrics["f1"] < 0.95 or metrics["false_positive"] + metrics["false_negative"] > 0 else "Limited"} — error counts and metric gaps relative to the coupled Tranco/PhishTank test set support distribution shift.

5. **Suitability as adaptive production stream?** {"Suitable as a controlled external/OOD stream for demonstrating adaptive learning, provided protocol treats PhiUSIIL as evaluation/stream data (not silent train contamination) and documents label semantics." if metrics["f1"] < 0.99 else "Limited stress for adaptation because performance remains near ceiling; prefer stronger shift injection or harder subsets."}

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
        expected_model_name="LightGBM",
    )
    if list(bundle.feature_columns) != list(MODEL_FEATURE_COLUMNS):
        raise RuntimeError("Bundle feature order does not match Catalog v2 contract.")

    logger.info("Loading PhiUSIIL identity columns from %s", DATA_PATH)
    identity = load_phiusiil_identity(DATA_PATH)
    urls = identity["url"].tolist()
    y_true = identity["label"].to_numpy(dtype=int)

    logger.info("Extracting Catalog v2 features for %d URLs...", len(urls))
    fe_started = time.perf_counter()
    X = extract_catalog_features(urls)
    fe_seconds = time.perf_counter() - fe_started
    if list(X.columns) != list(bundle.feature_columns):
        raise RuntimeError("Extracted feature order mismatch vs deployed bundle.")

    logger.info("Running inference...")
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
            "True Label": y_true,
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
        "experiment": "phiusiil_pre_adaptive_baseline",
        "adaptive_learning": False,
        "retraining": False,
        "vendor_features_used": False,
        "feature_source": "Catalog v2 extract_features_batch",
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
        "PhiUSIIL baseline | n=%d | f1=%.6f | acc=%.6f | fp=%d | fn=%d",
        len(identity),
        metrics.f1,
        metrics.accuracy,
        metrics.false_positive,
        metrics.false_negative,
    )


if __name__ == "__main__":
    main()
