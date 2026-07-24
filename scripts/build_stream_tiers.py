"""Partition PhiUSIIL difficulty scores into Easy / Medium / Hard streams.

Uses data-driven tertiles of ``difficulty_score`` (0–33rd / 33rd–66th /
66th–100th percentiles). Within each tier, rows keep ascending
``sample_index`` order (no shuffle).

Does not modify adaptive learning, FE v2, or models.
Does not create adaptive streaming batches.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.constants import PROJECT_ROOT
from src.ml.stream_difficulty import STREAM_DIFFICULTY_REPORT_DIR

ROOT = PROJECT_ROOT
SCORES_CSV = STREAM_DIFFICULTY_REPORT_DIR / "sample_difficulty_scores.csv"
OUT_DIR = STREAM_DIFFICULTY_REPORT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("stream_tiers")


def assign_tertile_tiers(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Assign easy/medium/hard using difficulty_score tertiles.

    Percentile cut-points are computed on ``difficulty_score``. Ties are broken
    with ``rank(method='first')`` so the three tiers have equal cardinality
    (data-driven thirds) while remaining fully reproducible given stable input
    order.
    """
    scored = frame.copy()
    scored = scored.sort_values("sample_index", kind="mergesort").reset_index(drop=True)

    p33, p66 = np.quantile(scored["difficulty_score"].to_numpy(dtype=float), [1 / 3, 2 / 3])
    # Rank-first then qcut → equal-size tertiles; labels follow increasing difficulty.
    ranks = scored["difficulty_score"].rank(method="first", ascending=True)
    scored["stream_tier"] = pd.qcut(
        ranks,
        q=3,
        labels=["easy", "medium", "hard"],
    ).astype(str)

    meta = {
        "partition_strategy": "difficulty_score_tertiles",
        "percentile_cuts": {"p33": float(p33), "p66": float(p66)},
        "tie_policy": "rank(method='first') then qcut into 3 equal-count tiers",
        "within_tier_order": "ascending sample_index (original external order preserved)",
        "shuffle": False,
    }
    return scored, meta


def tier_statistics(tier_frame: pd.DataFrame, *, tier_name: str) -> dict:
    """Compute required summary statistics for one stream tier."""
    y_true = tier_frame["true_label"].astype(int)
    y_pred = tier_frame["predicted_label"].astype(int)
    difficulty = tier_frame["difficulty_score"].astype(float)
    return {
        "tier": tier_name,
        "n_samples": int(len(tier_frame)),
        "min_difficulty": float(difficulty.min()),
        "max_difficulty": float(difficulty.max()),
        "mean_difficulty": float(difficulty.mean()),
        "median_difficulty": float(difficulty.median()),
        "error_rate": float((y_true != y_pred).mean()),
        "average_novelty_score": float(
            tier_frame["isolation_forest_novelty"].astype(float).mean()
        ),
        "average_novelty_percentile_vs_train": float(
            tier_frame["novelty_percentile_vs_train"].astype(float).mean()
        ),
        "average_uncertainty": float(tier_frame["uncertainty"].astype(float).mean()),
        "average_prediction_confidence": float(
            tier_frame["prediction_confidence"].astype(float).mean()
        ),
        "class_distribution": {
            "legitimate_0": int((y_true == 0).sum()),
            "phishing_1": int((y_true == 1).sum()),
            "phishing_rate": float((y_true == 1).mean()),
        },
        "predicted_phishing_rate": float((y_pred == 1).mean()),
        "sample_index_range": {
            "min": int(tier_frame["sample_index"].min()),
            "max": int(tier_frame["sample_index"].max()),
            "monotonic_increasing": bool(
                tier_frame["sample_index"].is_monotonic_increasing
            ),
        },
    }


def main() -> None:
    if not SCORES_CSV.exists():
        raise FileNotFoundError(SCORES_CSV)

    logger.info("Loading difficulty scores from %s", SCORES_CSV)
    scores = pd.read_csv(SCORES_CSV, low_memory=False)
    required = {
        "sample_index",
        "url",
        "true_label",
        "predicted_label",
        "prediction_probability",
        "prediction_confidence",
        "uncertainty",
        "isolation_forest_novelty",
        "novelty_percentile_vs_train",
        "difficulty_score",
    }
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"Missing columns in difficulty scores: {sorted(missing)}")

    scored, partition_meta = assign_tertile_tiers(scores)

    streams: dict[str, pd.DataFrame] = {}
    for tier in ("easy", "medium", "hard"):
        tier_df = (
            scored.loc[scored["stream_tier"] == tier]
            .sort_values("sample_index", kind="mergesort")
            .reset_index(drop=True)
        )
        streams[tier] = tier_df
        out_path = OUT_DIR / f"{tier}_stream.csv"
        tier_df.to_csv(out_path, index=False)
        logger.info("Wrote %s (%d rows)", out_path.name, len(tier_df))

    tier_stats = {
        tier: tier_statistics(frame, tier_name=tier) for tier, frame in streams.items()
    }

    means = [tier_stats[t]["mean_difficulty"] for t in ("easy", "medium", "hard")]
    validation = {
        "mean_difficulty_strictly_increasing": bool(means[0] < means[1] < means[2]),
        "mean_difficulty_sequence": {
            "easy": means[0],
            "medium": means[1],
            "hard": means[2],
        },
        "equal_count_tertiles": bool(
            tier_stats["easy"]["n_samples"]
            == tier_stats["medium"]["n_samples"]
            == tier_stats["hard"]["n_samples"]
        ),
        "counts": {t: tier_stats[t]["n_samples"] for t in ("easy", "medium", "hard")},
    }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_scores": str(SCORES_CSV.relative_to(ROOT)).replace("\\", "/"),
        "partition": partition_meta,
        "streams": tier_stats,
        "validation": validation,
        "outputs": {
            "easy_stream": "reports/stream_difficulty/easy_stream.csv",
            "medium_stream": "reports/stream_difficulty/medium_stream.csv",
            "hard_stream": "reports/stream_difficulty/hard_stream.csv",
        },
        "notes": [
            "Tertile partition of difficulty_score; no manual thresholds.",
            "Within-tier order preserves original sample_index (no shuffle).",
            "Adaptive learning / FE v2 / XGBoost were not modified.",
        ],
    }

    summary_path = OUT_DIR / "stream_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    logger.info("Wrote %s", summary_path)

    print("STREAM_TIERS_OK")
    print(
        "counts",
        validation["counts"],
        "means",
        validation["mean_difficulty_sequence"],
        "increasing",
        validation["mean_difficulty_strictly_increasing"],
    )


if __name__ == "__main__":
    main()
