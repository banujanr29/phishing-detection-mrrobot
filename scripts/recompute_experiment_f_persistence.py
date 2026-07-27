"""Recompute Experiment F persistence analysis from archived model versions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.adaptive.config import DDAP_RECENT_HOLDOUT_SIZE
from src.ml.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN
from src.ml.experiment_f_freeze import FROZEN_PARQUET
from src.ml.nb09_experiment import _safe_write_csv, extract_or_load_features, metrics_from_arrays

REPORT_DIR = PROJECT_ROOT / "reports" / "experiment_f"
ARCHIVE = REPORT_DIR / "adaptive_models" / "archive"
CACHE = REPORT_DIR / "cache" / "external_frozen_features.parquet"


def main() -> None:
    comparison = pd.read_csv(REPORT_DIR / "dual_distribution_comparison.csv")
    promoted = comparison[comparison["promoted"] == True].sort_values("train_end_global_index")  # noqa: E712

    stream = pd.read_parquet(FROZEN_PARQUET)
    features = extract_or_load_features(stream["url"].astype(str).tolist(), CACHE)
    scoring = features.copy()
    scoring[TARGET_COLUMN] = stream["label"].astype(int).values
    scoring["stream_index"] = stream.index.astype(int)

    eval_to_versions: dict[str, tuple[str, str]] = {}
    for meta_path in ARCHIVE.glob("metadata_v*.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eid = (meta.get("promotion_reason") or {}).get("ddap_eval_id")
        if eid:
            eval_to_versions[eid] = (str(meta.get("previous_version", "v1.0")), str(meta["version"]))

    rows = []
    holdout_size = DDAP_RECENT_HOLDOUT_SIZE
    for _, promo in promoted.iterrows():
        eid = str(promo["eval_id"])
        if eid not in eval_to_versions:
            continue
        dep_ver, prom_ver = eval_to_versions[eid]
        replaced = joblib.load(ARCHIVE / f"model_{dep_ver}.joblib")
        promoted_model = joblib.load(ARCHIVE / f"model_{prom_ver}.joblib")
        promo_end = int(promo["holdout_end_global_index"])
        for fstart in sorted(
            comparison.loc[comparison["holdout_start_global_index"] > promo_end, "holdout_start_global_index"].unique()
        ):
            fend = int(fstart) + holdout_size - 1
            subset = scoring[scoring["stream_index"].between(int(fstart), fend)]
            if len(subset) < holdout_size // 2:
                continue
            x = subset.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
            y = subset[TARGET_COLUMN].astype(int).to_numpy()
            proba_r = replaced.predict_proba(x)[:, 1]
            proba_p = promoted_model.predict_proba(x)[:, 1]
            pred_r = (proba_r >= 0.5).astype(int)
            pred_p = (proba_p >= 0.5).astype(int)
            m_r = metrics_from_arrays(y, pred_r, proba_r)
            m_p = metrics_from_arrays(y, pred_p, proba_p)
            rows.append(
                {
                    "source_eval_id": eid,
                    "replaced_version": dep_ver,
                    "promoted_version": prom_ver,
                    "future_holdout_start": int(fstart),
                    "future_holdout_end": fend,
                    "replaced_f1": m_r["f1"],
                    "promoted_f1": m_p["f1"],
                    "delta_f1_promoted_vs_replaced": float(m_p["f1"] - m_r["f1"]),
                    "replaced_fp": m_r["false_positive"],
                    "promoted_fp": m_p["false_positive"],
                    "replaced_fn": m_r["false_negative"],
                    "promoted_fn": m_p["false_negative"],
                }
            )

    df = pd.DataFrame(rows)
    _safe_write_csv(df, REPORT_DIR / "persistence_analysis.csv")
    print(f"Wrote {len(df)} persistence rows")
    if len(df):
        print(f"Positive persistence rate: {(df['delta_f1_promoted_vs_replaced'] > 0).mean():.3f}")


if __name__ == "__main__":
    main()
