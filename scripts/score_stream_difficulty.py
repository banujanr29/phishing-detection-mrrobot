"""Score PhiUSIIL external samples for Notebook 09 progressive-stream design.

Fits Isolation Forest novelty on FE v2 training features, scores each external
URL with novelty + deployed XGBoost uncertainty, and writes artefacts under
``reports/stream_difficulty/``.

Does not create Easy/Medium/Hard tiers.
Does not modify the adaptive learning framework.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.feature_engineering import extract_features_batch
from src.ml.adaptive.version_manager import VersionManager
from src.ml.constants import (
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
)
from src.ml.stream_difficulty import (
    STREAM_DIFFICULTY_REPORT_DIR,
    StreamDifficultyScorer,
    dump_json,
    load_training_feature_frame,
    summarise_difficulty_frame,
    write_methodology_markdown,
)

ROOT = PROJECT_ROOT
DATA_PATH = ROOT / "datasets" / "raw" / "urls" / "PhiUSIIL_Phishing_URL_Dataset.csv"
OUT_DIR = STREAM_DIFFICULTY_REPORT_DIR
FIG_DIR = OUT_DIR / "figures"
CHUNK_SIZE = 5_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("stream_difficulty")


def load_phiusiil_identity(path: Path) -> pd.DataFrame:
    """Load URL + project-polarity labels from PhiUSIIL."""
    frame = pd.read_csv(path, usecols=["URL", "label"], low_memory=False)
    frame = frame.rename(columns={"URL": "url", "label": "label_uci"})
    frame["url"] = frame["url"].astype(str)
    frame["label_uci"] = frame["label_uci"].astype(int)
    # UCI: 1=legitimate, 0=phishing → project: 1=phishing, 0=legitimate
    frame["true_label"] = (1 - frame["label_uci"]).astype(int)
    return frame.reset_index(drop=True)


def extract_catalog_features(urls: list[str]) -> pd.DataFrame:
    """Extract FE v2 Catalog features with official canonicalization."""
    parts: list[pd.DataFrame] = []
    for start in range(0, len(urls), CHUNK_SIZE):
        chunk = urls[start : start + CHUNK_SIZE]
        features = extract_features_batch(chunk, validate=False, canonicalize=True)
        parts.append(features.loc[:, list(MODEL_FEATURE_COLUMNS)].astype(float))
        logger.info(
            "Extracted features %d–%d / %d",
            start + 1,
            min(start + CHUNK_SIZE, len(urls)),
            len(urls),
        )
    return pd.concat(parts, ignore_index=True)


def plot_distributions(scored: pd.DataFrame, out_dir: Path) -> list[str]:
    """Save readable difficulty-component histograms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    panels = [
        ("difficulty_score", "Composite difficulty score"),
        ("novelty_percentile_vs_train", "Novelty percentile vs train"),
        ("uncertainty", "Model uncertainty (1 − confidence)"),
        ("prediction_confidence", "Prediction confidence"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    for ax, (col, title) in zip(axes.ravel(), panels):
        ax.hist(scored[col].to_numpy(dtype=float), bins=40, color="#2F4F4F", edgecolor="white")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        "PhiUSIIL Stream Difficulty Components (FE v2 + Deployed XGBoost)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    path = out_dir / "difficulty_component_distributions.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)).replace("\\", "/"))
    return paths


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    logger.info("Loading FE v2 training features for Isolation Forest reference")
    train_x, train_y = load_training_feature_frame()
    scorer = StreamDifficultyScorer()
    fit_summary = scorer.fit_reference(train_x, train_labels=train_y)
    scorer.save(OUT_DIR / "difficulty_scorer.joblib")
    write_methodology_markdown(OUT_DIR / "methodology.md", spec=scorer.method_spec())
    dump_json(OUT_DIR / "methodology.json", asdict(scorer.method_spec()))

    logger.info("Loading PhiUSIIL identity rows")
    identity = load_phiusiil_identity(DATA_PATH)
    urls = identity["url"].tolist()

    logger.info("Extracting FE v2 features for %d URLs", len(urls))
    t0 = time.perf_counter()
    features = extract_catalog_features(urls)
    extract_s = time.perf_counter() - t0
    if list(features.columns) != list(MODEL_FEATURE_COLUMNS):
        raise RuntimeError("Feature column order mismatch vs MODEL_FEATURE_COLUMNS.")

    logger.info("Scoring with deployed XGBoost (VersionManager authority)")
    model = VersionManager().get_current_model()
    t1 = time.perf_counter()
    proba = np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    pred = (proba >= 0.5).astype(int)
    infer_s = time.perf_counter() - t1

    metrics = scorer.score_features(features, probabilities=proba, predictions=pred)
    scored = pd.concat(
        [
            identity.loc[:, ["url", "label_uci", "true_label"]].reset_index(drop=True),
            metrics.reset_index(drop=True),
        ],
        axis=1,
    )
    # Friendly aliases requested by the task brief.
    scored = scored.rename(
        columns={
            "true_label": "true_label",
            "predicted_label": "predicted_label",
            "prediction_probability": "prediction_probability",
            "prediction_confidence": "prediction_confidence",
        }
    )
    scored.insert(0, "sample_index", np.arange(len(scored), dtype=int))

    csv_path = OUT_DIR / "sample_difficulty_scores.csv"
    scored.to_csv(csv_path, index=False)

    summary = summarise_difficulty_frame(scored)
    summary.update(
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "external_dataset": str(DATA_PATH.relative_to(ROOT)).replace("\\", "/"),
            "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
            "feature_matrix_version": FEATURE_MATRIX_VERSION,
            "model_authority": "models/deployed/current_model.joblib",
            "fit_summary": fit_summary,
            "feature_extraction_seconds": extract_s,
            "inference_seconds": infer_s,
            "elapsed_seconds": time.perf_counter() - started,
            "output_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        }
    )
    figure_paths = plot_distributions(scored, FIG_DIR)
    summary["figures"] = figure_paths
    dump_json(OUT_DIR / "summary_stats.json", summary)

    # Compact preview for quick inspection.
    preview = scored.nlargest(20, "difficulty_score")
    preview.to_csv(OUT_DIR / "preview_hardest_20.csv", index=False)
    scored.nsmallest(20, "difficulty_score").to_csv(
        OUT_DIR / "preview_easiest_20.csv", index=False
    )

    logger.info("Wrote %s (%d rows)", csv_path, len(scored))
    logger.info(
        "difficulty_score mean=%.4f p50=%.4f | error_rate=%.4f",
        summary["difficulty_score"]["mean"],
        summary["difficulty_score"]["p50"],
        summary.get("error_rate", float("nan")),
    )
    print("STREAM_DIFFICULTY_OK")
    print(f"rows={len(scored)}")
    print(f"csv={csv_path}")


if __name__ == "__main__":
    main()
