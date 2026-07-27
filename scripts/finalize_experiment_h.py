"""Finalize Experiment H analysis and endpoint evaluation from saved artefacts."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from src.ml.adaptive.ddap import evaluate_model_on_frame
from src.ml.constants import MODEL_FEATURE_COLUMNS, REPORTS_DIR, TARGET_COLUMN
from src.ml.experiment_h import (
    FINAL_EVAL_DIR,
    F_MODEL_PATH,
    G_RECOVERED_PATH,
    THRESHOLD,
    V1_MODEL_PATH,
    _compare_baseline_to_v1,
    _enrich_prob_metrics,
    _probability_shift_rows,
)
from src.ml.experiment_h_analysis import run_experiment_h_analysis
from src.ml.experiment_h_baseline import load_reduced_baseline
from src.ml.nb09_experiment import _dump_json, _safe_write_csv, load_train_validation

REPORT_DIR = REPORTS_DIR / "experiment_h"
DATA_DIR = PROJECT_ROOT / "data" / "experiment_h"


def _score_one(model, path: Path, label: str, world: str) -> dict:
    df = pd.read_parquet(path, columns=[*MODEL_FEATURE_COLUMNS, TARGET_COLUMN])
    m = evaluate_model_on_frame(model, df, threshold=THRESHOLD)
    row = {
        "model": label,
        "world": world,
        "accuracy": m.get("accuracy"),
        "precision": m.get("precision"),
        "recall": m.get("recall"),
        "f1": m.get("f1"),
        "tp": m.get("true_positive"),
        "tn": m.get("true_negative"),
        "fp": m.get("false_positive"),
        "fn": m.get("false_negative"),
    }
    del df
    gc.collect()
    return row


def main() -> None:
    temporal_df = pd.read_csv(REPORT_DIR / "temporal_metrics.csv")
    error_df = pd.read_csv(REPORT_DIR / "error_decomposition.csv")
    baseline_vs_v1 = json.loads((REPORT_DIR / "baseline_vs_v1.json").read_text(encoding="utf-8"))
    _, manifest = load_reduced_baseline(DATA_DIR)

    h_baseline = joblib.load(REPORT_DIR / "models" / "h_baseline.joblib")
    h_adaptive = joblib.load(REPORT_DIR / "models" / "h_adaptive_endpoint.joblib")
    v1_model = joblib.load(V1_MODEL_PATH)

    _, val_df = load_train_validation()
    prob_rows = _probability_shift_rows(h_baseline, val_df, label="H-Baseline", world="historical_validation")
    prob_rows.extend(_probability_shift_rows(v1_model, val_df, label="v1.0", world="historical_validation"))
    prob_rows.extend(_probability_shift_rows(h_adaptive, val_df, label="H-Adaptive", world="historical_validation"))
    prob_df = pd.DataFrame(prob_rows)

    f_model = joblib.load(F_MODEL_PATH) if F_MODEL_PATH.exists() else None
    g_model = joblib.load(G_RECOVERED_PATH) if G_RECOVERED_PATH.exists() else None

    endpoint_rows = []
    for world, path in [
        ("historical", FINAL_EVAL_DIR / "historical_final_test.parquet"),
        ("recent", FINAL_EVAL_DIR / "recent_final_test.parquet"),
        ("mixed", FINAL_EVAL_DIR / "mixed_final_test.parquet"),
    ]:
        endpoint_rows.append(_score_one(h_baseline, path, "H-Baseline", world))
        endpoint_rows.append(_score_one(h_adaptive, path, "H-Adaptive", world))
        endpoint_rows.append(_score_one(v1_model, path, "v1.0", world))
        if f_model is not None:
            endpoint_rows.append(_score_one(f_model, path, "F", world))
        if g_model is not None:
            endpoint_rows.append(_score_one(g_model, path, "G", world))
        gc.collect()

    endpoint_df = pd.DataFrame(endpoint_rows)
    _safe_write_csv(endpoint_df, REPORT_DIR / "endpoint_comparison.csv")

    historical_rows = pd.read_csv(REPORT_DIR / "historical_metrics.csv")
    run_summary = json.loads((REPORT_DIR / "run_summary.json").read_text(encoding="utf-8")) if (REPORT_DIR / "run_summary.json").exists() else {}
    elapsed = float(run_summary.get("elapsed_seconds", 0.0))

    analysis = run_experiment_h_analysis(
        report_dir=REPORT_DIR,
        temporal_df=temporal_df,
        historical_df=historical_rows,
        error_df=error_df,
        prob_df=prob_df,
        endpoint_df=endpoint_df,
        baseline_vs_v1=baseline_vs_v1,
        manifest=manifest,
        elapsed_seconds=elapsed,
    )
    _dump_json(REPORT_DIR / "experiment_summary.json", analysis)
    print("Verdict:", analysis["verdict"])
    print("Primary mean delta:", analysis["primary_endpoint"]["mean"])


if __name__ == "__main__":
    main()
