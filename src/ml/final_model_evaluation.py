"""Post-experiment mixed-distribution model evaluation (Notebook 14).

Phases:
  1. Dataset construction + freeze (no model scoring)
  2. Final G counterfactual artefact recovery + verification
  3. Endpoint model scoring on frozen test sets
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.feature_engineering.utils import normalize_url
from src.ml.adaptive.replay_memory import build_rwr_and_replay_frames
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.constants import (
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    VALIDATION_CSV_PATH,
)
from src.ml.nb09_experiment import load_train_validation
from src.ml.experiment_f import FROZEN_PARQUET as EXP_F_FROZEN_PARQUET
from src.ml.metrics import evaluate_binary_classification
from src.ml.nb09_experiment import extract_or_load_features

logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data" / "final_evaluation"
REPORT_DIR = PROJECT_ROOT / "reports" / "final_model_evaluation"
FIG_DIR = REPORT_DIR / "figures"
MODEL_DIR = REPORT_DIR / "models"

THRESHOLD = 0.5
MIXED_SEED = 42
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 42
RECENT_TARGET_ROWS = 50_000
RECENT_START = datetime(2023, 1, 1, 0, 0, 0)
RECENT_END = datetime(2023, 1, 31, 23, 59, 59)

FINAL_G_EVAL_ID = "ca68de99-3bbd-4b3a-9db7-a212d1aa7dbd"
FINAL_G_TRAIN_END = 49_499
FINAL_G_HOLDOUT_START = 49_500
FINAL_G_HOLDOUT_END = 49_999

V1_MODEL = PROJECT_ROOT / "models" / "archive" / "model_v1.0.joblib"
F_MODEL = PROJECT_ROOT / "reports" / "experiment_f" / "adaptive_models" / "deployed" / "current_model.joblib"
G_FULL_DIR = PROJECT_ROOT / "reports" / "experiment_g" / "full"
G_MATCHED = G_FULL_DIR / "matched_f_vs_g.csv"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_df_parquet(path: Path) -> str:
    return _sha256_file(path)


def _ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def _duplicate_audit(frame: pd.DataFrame) -> dict[str, Any]:
    urls = frame["url"].astype(str)
    normalized = urls.map(normalize_url)
    return {
        "rows": len(frame),
        "unique_raw_urls": int(urls.nunique()),
        "duplicate_raw_url_rows": int(urls.duplicated(keep=False).sum()),
        "unique_normalized_urls": int(normalized.nunique()),
        "duplicate_normalized_url_rows": int(normalized.duplicated(keep=False).sum()),
    }


def _load_url_sets() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for name, path in (
        ("train", TRAIN_CSV_PATH),
        ("validation", VALIDATION_CSV_PATH),
        ("test", TEST_CSV_PATH),
    ):
        out[name] = set(pd.read_csv(path, usecols=["url"])["url"].astype(str))
    return out


def _load_normalized_sets(raw: dict[str, set[str]]) -> dict[str, set[str]]:
    return {k: {normalize_url(u) for u in v} for k, v in raw.items()}


def _load_frozen_fg_urls() -> tuple[set[str], set[str]]:
    fg = pd.read_parquet(EXP_F_FROZEN_PARQUET, columns=["url"])
    urls = fg["url"].astype(str)
    return set(urls), {normalize_url(u) for u in urls}


def _load_phiusiil_urls() -> tuple[set[str], set[str]]:
    raw_path = PROJECT_ROOT / "datasets" / "raw" / "urls" / "PhiUSIIL_Phishing_URL_Dataset.csv"
    urls: set[str] = set()
    if raw_path.exists():
        urls.update(pd.read_csv(raw_path, usecols=["URL"], low_memory=False)["URL"].astype(str))
    raw = urls
    return raw, {normalize_url(u) for u in raw}


def _overlap_counts(frame: pd.DataFrame) -> dict[str, Any]:
    raw_sets = _load_url_sets()
    norm_sets = _load_normalized_sets(raw_sets)
    fg_raw, fg_norm = _load_frozen_fg_urls()
    ph_raw, ph_norm = _load_phiusiil_urls()

    urls = frame["url"].astype(str)
    normalized = urls.map(normalize_url)

    def _cnt(series: pd.Series, ref: set[str]) -> int:
        return int(series.isin(ref).sum())

    any_internal = raw_sets["train"] | raw_sets["validation"] | raw_sets["test"]
    any_internal_norm = norm_sets["train"] | norm_sets["validation"] | norm_sets["test"]

    raw_internal = _cnt(urls, any_internal)
    norm_internal = _cnt(normalized, any_internal_norm)
    raw_fg = _cnt(urls, fg_raw)
    norm_fg = _cnt(normalized, fg_norm)

    return {
        "raw_overlap_train": _cnt(urls, raw_sets["train"]),
        "raw_overlap_validation": _cnt(urls, raw_sets["validation"]),
        "raw_overlap_test": _cnt(urls, raw_sets["test"]),
        "raw_overlap_any_internal": raw_internal,
        "normalized_overlap_any_internal": norm_internal,
        "raw_overlap_frozen_fg": raw_fg,
        "normalized_overlap_frozen_fg": norm_fg,
        "raw_overlap_phiusiil": _cnt(urls, ph_raw),
        "normalized_overlap_phiusiil": _cnt(normalized, ph_norm),
    }


def _remove_overlap_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    raw_sets = _load_url_sets()
    any_internal = raw_sets["train"] | raw_sets["validation"] | raw_sets["test"]
    any_internal_norm = _load_normalized_sets(raw_sets)
    any_internal_norm = any_internal_norm["train"] | any_internal_norm["validation"] | any_internal_norm["test"]
    fg_raw, fg_norm = _load_frozen_fg_urls()

    urls = frame["url"].astype(str)
    normalized = urls.map(normalize_url)
    raw_hit = urls.isin(any_internal) | urls.isin(fg_raw)
    norm_hit = normalized.isin(any_internal_norm) | normalized.isin(fg_norm)
    remove = raw_hit | norm_hit
    removed = int(remove.sum())
    raw_only = int((raw_hit & ~norm_hit).sum())
    norm_only = int((norm_hit & ~raw_hit).sum())
    both = int((raw_hit & norm_hit).sum())
    cleaned = frame.loc[~remove].reset_index(drop=True)
    stats = {
        "total_removed": removed,
        "raw_only_removed": raw_only,
        "normalized_only_removed": norm_only,
        "both_raw_and_normalized_removed": both,
    }
    return cleaned, stats


def _fe_v2_audit(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache = DATA_DIR / "_fe_extract_cache.parquet"
    urls = frame["url"].astype(str).tolist()
    features = extract_or_load_features(urls, cache)
    if len(features) != len(frame):
        raise RuntimeError("FE v2 row count mismatch during final evaluation dataset build.")

    train = pd.read_csv(TRAIN_CSV_PATH, usecols=[TARGET_COLUMN, *MODEL_FEATURE_COLUMNS])
    train_tuples = {
        tuple(row)
        for row in train.loc[:, list(MODEL_FEATURE_COLUMNS)].itertuples(index=False, name=None)
    }
    ext_tuples = list(features.itertuples(index=False, name=None))
    ext_unique = set(ext_tuples)
    seen = sum(1 for t in ext_tuples if t in train_tuples)
    n = len(ext_tuples)
    stats = {
        "unique_fe_v2_vectors": len(ext_unique),
        "feature_vector_redundancy": 1.0 - len(ext_unique) / n if n else 0.0,
        "rows_with_vectors_seen_in_train": seen,
        "fraction_vectors_seen_in_train": seen / n if n else 0.0,
        "fraction_vectors_unseen_in_train": 1.0 - seen / n if n else 0.0,
    }
    out = frame.copy()
    out.loc[:, list(MODEL_FEATURE_COLUMNS)] = features.values
    return out, stats


def _class_stats(frame: pd.DataFrame) -> dict[str, Any]:
    labels = frame[TARGET_COLUMN].astype(int)
    n_phish = int((labels == 1).sum())
    n = len(frame)
    return {
        "rows": n,
        "benign_count": int((labels == 0).sum()),
        "phishing_count": n_phish,
        "prevalence": float(n_phish / n) if n else 0.0,
    }


def build_historical_final() -> dict[str, Any]:
    """Phase 1: freeze Historical_Final from designated test split."""
    df = pd.read_csv(TEST_CSV_PATH)
    expected = 106_359
    if len(df) != expected:
        raise RuntimeError(f"Historical test row count {len(df)} != expected {expected}")

    audit = {
        "source_path": str(TEST_CSV_PATH),
        "source_sha256": _sha256_file(TEST_CSV_PATH),
        "duplicate_audit": _duplicate_audit(df),
        "class_stats": _class_stats(df),
        "prior_nb08_use": True,
        "prior_nb08_f1_v1_0": 0.923936,
        "used_for_adaptive_training": False,
        "used_for_ddap_promotion": False,
        "used_for_replay_memory": False,
        "designation": "DESIGNATED HISTORICAL TEST SET (not never-inspected for v1.0)",
    }

    out_path = DATA_DIR / "historical_final_test.parquet"
    df.to_parquet(out_path, index=False)
    audit["frozen_path"] = str(out_path)
    audit["frozen_sha256"] = _sha256_file(out_path)
    return audit


def build_recent_final() -> dict[str, Any]:
    """Phase 1: extract Jan 2023 DeepURLBench slice, clean, freeze."""
    from scripts.prepare_deepurlbench_external import (
        DEFAULT_SLICE,
        SliceSpec,
        duplicate_audit,
        extract_temporal_slice,
        overlap_audit,
    )

    slice_spec = SliceSpec(
        start=RECENT_START,
        end=RECENT_END,
        rationale=(
            "First chronological window from 2023-01-01 yielding ≥50,000 benign+phishing "
            "rows before overlap cleaning; January 2023 selected by temporal audit only."
        ),
    )
    pre_frame, bytes_read = extract_temporal_slice(slice_spec)
    pre_frame = pre_frame.sort_values("first_seen", kind="mergesort").reset_index(drop=True)
    if len(pre_frame) < RECENT_TARGET_ROWS:
        raise RuntimeError(
            f"January 2023 slice has only {len(pre_frame)} rows; need {RECENT_TARGET_ROWS}."
        )
    pre_frame = pre_frame.iloc[:RECENT_TARGET_ROWS].copy()
    pre_clean = len(pre_frame)

    pre_overlap = overlap_audit(pre_frame)
    cleaned, removal_stats = _remove_overlap_rows(pre_frame)
    post_overlap = overlap_audit(cleaned)

    fe_frame, fe_stats = _fe_v2_audit(cleaned)
    dup = duplicate_audit(fe_frame)

    out_path = DATA_DIR / "recent_final_test.parquet"
    fe_frame.to_parquet(out_path, index=False)

    temporal = {
        "start": str(fe_frame["first_seen"].min()),
        "end": str(fe_frame["first_seen"].max()),
    }
    audit = {
        "source": "DeepInstinct/DeepURLBench urls_without_dns.parquet",
        "extraction_method": "remote row-group parquet via prepare_deepurlbench_external",
        "bytes_transferred_estimate": bytes_read,
        "temporal_bounds_pre_clean": temporal,
        "temporal_bounds_post_clean": temporal,
        "pre_clean_rows": pre_clean,
        "post_clean_rows": len(fe_frame),
        "class_stats": _class_stats(fe_frame),
        "duplicate_audit": dup,
        "overlap_pre_clean": pre_overlap,
        "overlap_post_clean": post_overlap,
        "overlap_removals": removal_stats,
        "phiusiil_overlap_post_clean": {
            "raw": post_overlap["raw_overlap_phiusiil"],
            "normalized": post_overlap["normalized_overlap_phiusiil"],
        },
        "fe_v2_audit": fe_stats,
        "frozen_path": str(out_path),
        "frozen_sha256": _sha256_file(out_path),
    }
    return audit


def build_mixed_final(hist_audit: dict[str, Any], recent_audit: dict[str, Any]) -> dict[str, Any]:
    """Construct 50:50 stratified historical + chronological recent mixture."""
    hist = pd.read_parquet(DATA_DIR / "historical_final_test.parquet")
    recent = pd.read_parquet(DATA_DIR / "recent_final_test.parquet")
    n_h, n_r = len(hist), len(recent)
    n = min(n_h, n_r)

    hist_sample, _ = train_test_split(
        hist,
        train_size=n,
        stratify=hist[TARGET_COLUMN],
        random_state=MIXED_SEED,
    )
    hist_sample = hist_sample.sort_index().reset_index(drop=True)
    recent_sample = recent.iloc[:n].copy().reset_index(drop=True)

    hist_sample["source_distribution"] = "historical"
    recent_sample["source_distribution"] = "recent"
    if "first_seen" not in hist_sample.columns:
        hist_sample["first_seen"] = pd.NaT
    mixed = pd.concat([hist_sample, recent_sample], ignore_index=True)

    idx_path = DATA_DIR / "historical_subsample_indices.csv"
    pd.DataFrame({"original_index": hist_sample.index, "seed": MIXED_SEED, "n": n}).to_csv(
        idx_path, index=False
    )

    out_path = DATA_DIR / "mixed_final_test.parquet"
    mixed.to_parquet(out_path, index=False)

    return {
        "n_per_component": n,
        "total_rows": len(mixed),
        "historical_component_prevalence": _class_stats(hist_sample)["prevalence"],
        "recent_component_prevalence": _class_stats(recent_sample)["prevalence"],
        "mixed_overall_prevalence": _class_stats(mixed)["prevalence"],
        "historical_subsample_seed": MIXED_SEED,
        "historical_subsample_method": "stratified_random",
        "recent_subsample_method": "chronological_first_n",
        "source_distribution_counts": mixed["source_distribution"].value_counts().to_dict(),
        "frozen_path": str(out_path),
        "frozen_sha256": _sha256_file(out_path),
        "historical_subsample_indices_path": str(idx_path),
    }


def write_preregistration() -> None:
    text = f"""# Post-Experiment Mixed-Distribution Model Evaluation — Pre-Registration

Generated (UTC): {_utc_now()}

## Purpose

Evaluate endpoint models (v1.0, F v1.59, recovered G counterfactual) on:
- Historical_Final (`datasets/ml/test.csv`)
- Recent_Final (DeepURLBench January 2023, untouched by F/G)
- Mixed_Final (50:50 stratified historical + chronological recent)

## Test datasets

| Component | Source | Notes |
|-----------|--------|-------|
| Historical | `test.csv` | Prior NB08 use for v1.0 disclosed |
| Recent | DeepURLBench 2023-01 | Remote parquet extraction |
| Mixed | 50:50, seed={MIXED_SEED} | Balanced distribution stress test |

## Overlap policy

Remove raw or normalized URL overlap vs train/val/test and frozen F/G stream.
PhiUSIIL: flag only, do not remove.

## Models

- v1.0: `models/archive/model_v1.0.joblib`
- F v1.59: `reports/experiment_f/adaptive_models/deployed/current_model.joblib`
- G: recovered final counterfactual at eval `{FINAL_G_EVAL_ID}`

## Threshold

{THRESHOLD} (frozen)

## Primary endpoint

ΔF1_Mixed(F v1.59 − v1.0) via combined confusion matrix (not averaged F1).

If G verified: also ΔF1_Mixed(G − v1.0) and ΔF1_Mixed(G − F).

## Bootstrap

B={BOOTSTRAP_B}, seed={BOOTSTRAP_SEED}, paired indices.

## Interpretation

Pre-defined cases A–E from `docs/Final_Mixed_Distribution_Evaluation_Design.md`.
"""
    (REPORT_DIR / "preregistration.md").write_text(text, encoding="utf-8")


def run_phase1_freeze() -> dict[str, Any]:
    """Execute Phase 1 only — no model scoring."""
    _ensure_dirs()
    write_preregistration()

    hist_audit = build_historical_final()
    recent_audit = build_recent_final()
    mixed_audit = build_mixed_final(hist_audit, recent_audit)

    metadata = {
        "frozen_at_utc": _utc_now(),
        "phase": "1_dataset_freeze",
        "historical_final": hist_audit,
        "recent_final": recent_audit,
        "mixed_final": mixed_audit,
        "selection_rules": {
            "recent_start": RECENT_START.isoformat(sep=" "),
            "recent_target_rows_pre_clean": RECENT_TARGET_ROWS,
            "mixed_seed": MIXED_SEED,
            "mixed_ratio": "50:50 row-balanced components",
        },
    }
    meta_path = DATA_DIR / "final_test_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    manifest = {
        "frozen_at_utc": metadata["frozen_at_utc"],
        "historical_final_sha256": hist_audit["frozen_sha256"],
        "recent_final_sha256": recent_audit["frozen_sha256"],
        "mixed_final_sha256": mixed_audit["frozen_sha256"],
        "source_test_csv_sha256": hist_audit["source_sha256"],
    }
    (REPORT_DIR / "test_freeze_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    audit_md = f"""# Final Evaluation Dataset Audit

Generated (UTC): {_utc_now()}

## Historical_Final

- Rows: {hist_audit['class_stats']['rows']}
- Prevalence: {hist_audit['class_stats']['prevalence']:.4f}
- SHA-256: `{hist_audit['frozen_sha256']}`
- **Limitation:** v1.0 scored once in NB08 (F1={hist_audit['prior_nb08_f1_v1_0']})

## Recent_Final

- Pre-clean rows: {recent_audit['pre_clean_rows']}
- Post-clean rows: {recent_audit['post_clean_rows']}
- Temporal: {recent_audit['temporal_bounds_post_clean']['start']} → {recent_audit['temporal_bounds_post_clean']['end']}
- Overlap removed: {recent_audit['overlap_removals']}
- FE vectors seen in train: {recent_audit['fe_v2_audit']['fraction_vectors_seen_in_train']:.2%}
- SHA-256: `{recent_audit['frozen_sha256']}`

## Mixed_Final

- Rows: {mixed_audit['total_rows']} ({mixed_audit['n_per_component']} per component)
- SHA-256: `{mixed_audit['frozen_sha256']}`

**Checkpoint:** Datasets frozen. No model predictions generated in Phase 1.
"""
    (REPORT_DIR / "dataset_audit.md").write_text(audit_md, encoding="utf-8")
    return metadata


def recover_final_g_candidate() -> dict[str, Any]:
    """Phase 2: reconstruct final G counterfactual and verify on Experiment G holdout."""
    if not G_MATCHED.exists():
        return {"status": "G_RECOVERY_FAILED", "reason": "matched_f_vs_g.csv missing"}

    stream = pd.read_parquet(EXP_F_FROZEN_PARQUET)
    cache = G_FULL_DIR / "cache" / "recovery_features.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    features = extract_or_load_features(stream["url"].astype(str).tolist(), cache)

    eligible_rows: list[dict[str, Any]] = []
    for i in range(FINAL_G_TRAIN_END + 1):
        row_feats = {c: float(features.iloc[i][c]) for c in MODEL_FEATURE_COLUMNS}
        eligible_rows.append(
            {
                **row_feats,
                TARGET_COLUMN: int(stream.iloc[i]["label"]),
                "url": str(stream.iloc[i]["url"]),
                "prediction_id": str(i),
            }
        )
    eligible_frame = pd.DataFrame(eligible_rows)

    recent_frame, replay_frame, replay_audit = build_rwr_and_replay_frames(
        eligible_frame,
        rwr_window_size=10_000,
        replay_memory_size=5_000,
        train_end_global_index=FINAL_G_TRAIN_END,
        seed=42,
    )

    train_df, val_df = load_train_validation()
    engine = RetrainingEngine(enable_ppaw=False)
    g_adaptive = pd.concat(
        [
            recent_frame.drop(columns=["prediction_id", "url"], errors="ignore"),
            replay_frame.drop(columns=["prediction_id", "url"], errors="ignore"),
        ],
        ignore_index=True,
    )
    g_result = engine.train_candidate_model(
        original_training_df=train_df,
        adaptive_dataset_df=g_adaptive,
        validation_df=val_df,
        feature_columns=list(MODEL_FEATURE_COLUMNS),
    )
    g_model = g_result["candidate_model"]
    out_model = MODEL_DIR / "recovered_final_g_candidate.joblib"
    joblib.dump(g_model, out_model)

    holdout = stream.iloc[FINAL_G_HOLDOUT_START : FINAL_G_HOLDOUT_END + 1].copy()
    h_feats = features.iloc[FINAL_G_HOLDOUT_START : FINAL_G_HOLDOUT_END + 1]
    x = h_feats.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    y_true = holdout["label"].astype(int).to_numpy()
    proba = g_model.predict_proba(x)[:, 1]
    y_pred = (proba >= THRESHOLD).astype(int)
    recovered = evaluate_binary_classification(y_true, y_pred, proba, threshold=THRESHOLD)

    expected_row = pd.read_csv(G_MATCHED)
    expected_row = expected_row.loc[expected_row["eval_id"] == FINAL_G_EVAL_ID].iloc[0]
    expected = {
        "recent_f1": float(expected_row["g_candidate_recent_f1"]),
        "recent_precision": float(expected_row["g_candidate_recent_precision"]),
        "recent_recall": float(expected_row["g_candidate_recent_recall"]),
        "historical_f1": float(expected_row["g_candidate_historical_f1"]),
    }
    tol = 0.02
    verified = (
        abs(recovered.f1 - expected["recent_f1"]) <= tol
        and abs(recovered.precision - expected["recent_precision"]) <= tol
        and abs(recovered.recall - expected["recent_recall"]) <= tol
    )

    val_df_full = pd.read_csv(VALIDATION_CSV_PATH, usecols=[TARGET_COLUMN, *MODEL_FEATURE_COLUMNS])
    xv = val_df_full.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    yv = val_df_full[TARGET_COLUMN].astype(int).to_numpy()
    pv = g_model.predict_proba(xv)[:, 1]
    ypv = (pv >= THRESHOLD).astype(int)
    hist_recovered = evaluate_binary_classification(yv, ypv, pv, threshold=THRESHOLD)

    manifest = {
        "status": "G_RECOVERY_VERIFIED" if verified else "G_RECOVERY_FAILED",
        "eval_id": FINAL_G_EVAL_ID,
        "train_end_global_index": FINAL_G_TRAIN_END,
        "replay_audit": replay_audit,
        "training_rows_g": len(g_adaptive),
        "verification_holdout_rows": len(holdout),
        "expected_recent": expected,
        "recovered_recent": {
            "f1": recovered.f1,
            "precision": recovered.precision,
            "recall": recovered.recall,
            "tp": recovered.true_positive,
            "tn": recovered.true_negative,
            "fp": recovered.false_positive,
            "fn": recovered.false_negative,
        },
        "expected_historical_f1": float(expected_row["g_candidate_historical_f1"]),
        "recovered_historical_f1": hist_recovered.f1,
        "tolerance": tol,
        "model_path": str(out_model),
        "recovered_at_utc": _utc_now(),
    }
    (MODEL_DIR / "recovery_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_model(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def _score_model(model: Any, frame: pd.DataFrame) -> dict[str, Any]:
    x = frame.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    y_true = frame[TARGET_COLUMN].astype(int).to_numpy()
    proba = model.predict_proba(x)[:, 1]
    y_pred = (proba >= THRESHOLD).astype(int)
    metrics = evaluate_binary_classification(y_true, y_pred, proba, threshold=THRESHOLD)
    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": proba,
    }


def _metrics_row(model_label: str, world: str, m: Any) -> dict[str, Any]:
    return {
        "model": model_label,
        "world": world,
        "accuracy": m.accuracy,
        "precision": m.precision,
        "recall": m.recall,
        "f1": m.f1,
        "tp": m.true_positive,
        "tn": m.true_negative,
        "fp": m.false_positive,
        "fn": m.false_negative,
        "n_samples": m.n_samples,
        "threshold": THRESHOLD,
    }


def paired_bootstrap_f1(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y_true)
    y_true = y_true.astype(int)
    deltas: list[float] = []

    def _f1_from_pred(y: np.ndarray, pred: np.ndarray) -> float:
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        if tp + fp == 0 or tp + fn == 0:
            return 0.0
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        denom = prec + rec
        return float(2 * prec * rec / denom) if denom else 0.0

    for _ in range(BOOTSTRAP_B):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        fa = _f1_from_pred(yt, pred_a[idx])
        fb = _f1_from_pred(yt, pred_b[idx])
        deltas.append(fb - fa)
    arr = np.array(deltas)
    return {
        "mean_delta_f1": float(arr.mean()),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
    }


def run_phase3_scoring(g_manifest: dict[str, Any]) -> dict[str, Any]:
    """Phase 3: score frozen models on frozen test sets."""
    hist = pd.read_parquet(DATA_DIR / "historical_final_test.parquet")
    recent = pd.read_parquet(DATA_DIR / "recent_final_test.parquet")
    mixed = pd.read_parquet(DATA_DIR / "mixed_final_test.parquet")

    models: dict[str, Any] = {
        "v1.0": _load_model(V1_MODEL),
        "F_v1.59": _load_model(F_MODEL),
    }
    if g_manifest.get("status") == "G_RECOVERY_VERIFIED":
        models["G_counterfactual"] = _load_model(MODEL_DIR / "recovered_final_g_candidate.joblib")

    all_rows: list[dict[str, Any]] = []
    preds_store: dict[str, dict[str, np.ndarray]] = {}

    for label, model in models.items():
        for world, frame in (
            ("historical", hist),
            ("recent", recent),
            ("mixed", mixed),
        ):
            scored = _score_model(model, frame)
            preds_store[f"{label}|{world}"] = scored
            all_rows.append(_metrics_row(label, world, scored["metrics"]))

    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    metrics_df[metrics_df["world"] == "historical"].to_csv(REPORT_DIR / "historical_metrics.csv", index=False)
    metrics_df[metrics_df["world"] == "recent"].to_csv(REPORT_DIR / "recent_metrics.csv", index=False)
    metrics_df[metrics_df["world"] == "mixed"].to_csv(REPORT_DIR / "mixed_metrics.csv", index=False)

    cm_rows = []
    for _, r in metrics_df.iterrows():
        cm_rows.append(
            {
                "model": r["model"],
                "world": r["world"],
                "tp": r["tp"],
                "tn": r["tn"],
                "fp": r["fp"],
                "fn": r["fn"],
            }
        )
    pd.DataFrame(cm_rows).to_csv(REPORT_DIR / "confusion_matrices.csv", index=False)

    comparisons: list[dict[str, Any]] = []
    bootstrap: dict[str, Any] = {}
    pairs = [("F_v1.59", "v1.0")]
    if "G_counterfactual" in models:
        pairs.extend([("G_counterfactual", "v1.0"), ("G_counterfactual", "F_v1.59")])

    for world in ("historical", "recent", "mixed"):
        frame = {"historical": hist, "recent": recent, "mixed": mixed}[world]
        y_true = frame[TARGET_COLUMN].astype(int).to_numpy()
        for b_name, a_name in pairs:
            pb = preds_store[f"{b_name}|{world}"]["y_pred"]
            pa = preds_store[f"{a_name}|{world}"]["y_pred"]
            fb = preds_store[f"{b_name}|{world}"]["metrics"].f1
            fa = preds_store[f"{a_name}|{world}"]["metrics"].f1
            bs = paired_bootstrap_f1(y_true, pa, pb)
            comparisons.append(
                {
                    "world": world,
                    "model_b": b_name,
                    "model_a": a_name,
                    "delta_f1": fb - fa,
                    "delta_tp": int(preds_store[f"{b_name}|{world}"]["metrics"].true_positive)
                    - int(preds_store[f"{a_name}|{world}"]["metrics"].true_positive),
                    "delta_tn": int(preds_store[f"{b_name}|{world}"]["metrics"].true_negative)
                    - int(preds_store[f"{a_name}|{world}"]["metrics"].true_negative),
                    "delta_fp": int(preds_store[f"{b_name}|{world}"]["metrics"].false_positive)
                    - int(preds_store[f"{a_name}|{world}"]["metrics"].false_positive),
                    "delta_fn": int(preds_store[f"{b_name}|{world}"]["metrics"].false_negative)
                    - int(preds_store[f"{a_name}|{world}"]["metrics"].false_negative),
                    **bs,
                }
            )
            bootstrap[f"{world}|{b_name}_vs_{a_name}"] = bs

    pd.DataFrame(comparisons).to_csv(REPORT_DIR / "paired_comparisons.csv", index=False)
    (REPORT_DIR / "bootstrap_results.json").write_text(json.dumps(bootstrap, indent=2), encoding="utf-8")

    fe_rows = []
    train = pd.read_csv(TRAIN_CSV_PATH, usecols=list(MODEL_FEATURE_COLUMNS))
    train_tuples = {
        tuple(row) for row in train.itertuples(index=False, name=None)
    }
    recent_feats = recent.loc[:, list(MODEL_FEATURE_COLUMNS)]
    recent_tuples = [tuple(row) for row in recent_feats.itertuples(index=False, name=None)]
    seen_mask = np.array([t in train_tuples for t in recent_tuples])

    for label, model in models.items():
        for group_name, mask in (("fe_seen_in_train", seen_mask), ("fe_unseen_in_train", ~seen_mask)):
            sub = recent.loc[mask]
            if sub.empty:
                continue
            scored = _score_model(model, sub)
            m = scored["metrics"]
            fe_rows.append(
                {
                    "model": label,
                    "group": group_name,
                    "support": len(sub),
                    "prevalence": float(sub[TARGET_COLUMN].astype(int).mean()),
                    "precision": m.precision,
                    "recall": m.recall,
                    "f1": m.f1,
                }
            )
    pd.DataFrame(fe_rows).to_csv(REPORT_DIR / "recent_fe_familiarity_metrics.csv", index=False)

    _write_figures(metrics_df, comparisons)
    _write_summary(metrics_df, g_manifest, bootstrap)
    return {"metrics": metrics_df, "g_manifest": g_manifest, "bootstrap": bootstrap}


def _write_figures(metrics_df: pd.DataFrame, comparisons: list[dict[str, Any]]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    models = metrics_df["model"].unique()
    worlds = ["historical", "recent", "mixed"]

    for metric in ("f1", "precision", "recall"):
        fig, ax = plt.subplots(figsize=(10, 5))
        w = 0.25
        x = np.arange(len(worlds))
        for i, model in enumerate(models):
            vals = [
                float(metrics_df[(metrics_df["model"] == model) & (metrics_df["world"] == wr)][metric].iloc[0])
                for wr in worlds
            ]
            ax.bar(x + i * w, vals, width=w, label=model)
        ax.set_xticks(x + w)
        ax.set_xticklabels(worlds)
        ax.set_ylabel(metric.upper())
        ax.set_title(f"Three-world {metric.upper()} comparison")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"three_world_{metric}.png", dpi=160)
        plt.close(fig)

    comp_df = pd.DataFrame(comparisons)
    f_vs_v = comp_df[(comp_df["model_b"] == "F_v1.59") & (comp_df["model_a"] == "v1.0")]
    if not f_vs_v.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(f_vs_v["world"], f_vs_v["delta_f1"], color="#4c72b0")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("ΔF1 (F − v1.0)")
        ax.set_title("F1 delta vs v1.0 by evaluation world")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "f1_delta_f_vs_v1.png", dpi=160)
        plt.close(fig)

    if any(c["model_b"] == "G_counterfactual" for c in comparisons):
        fig, ax = plt.subplots(figsize=(8, 4))
        g_vs_f = comp_df[(comp_df["model_b"] == "G_counterfactual") & (comp_df["model_a"] == "F_v1.59")]
        ax.bar(g_vs_f["world"], g_vs_f["delta_f1"], color="#55a868")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("ΔF1 (G − F)")
        ax.set_title("Replay counterfactual delta vs F")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "f1_delta_g_vs_f.png", dpi=160)
        plt.close(fig)

    hist_f1 = metrics_df[metrics_df["world"] == "historical"].set_index("model")["f1"]
    rec_f1 = metrics_df[metrics_df["world"] == "recent"].set_index("model")["f1"]
    fig, ax = plt.subplots(figsize=(6, 6))
    for model in models:
        ax.scatter(hist_f1[model], rec_f1[model], s=120, label=model)
        ax.annotate(model, (hist_f1[model], rec_f1[model]), fontsize=9)
    ax.set_xlabel("Historical F1")
    ax.set_ylabel("Recent F1")
    ax.set_title("Stability–plasticity trade-off")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "stability_plasticity_tradeoff.png", dpi=160)
    plt.close(fig)


def _write_summary(metrics_df: pd.DataFrame, g_manifest: dict[str, Any], bootstrap: dict[str, Any]) -> None:
    pivot = metrics_df.pivot(index="model", columns="world", values="f1")
    summary = {
        "generated_at_utc": _utc_now(),
        "g_recovery_status": g_manifest.get("status"),
        "f1_matrix": pivot.to_dict(),
        "primary_bootstrap_mixed_f_vs_v1": bootstrap.get("mixed|F_v1.59_vs_v1.0"),
    }
    (REPORT_DIR / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pivot_str = pivot.round(4).to_string()
    md = f"""# Post-Experiment Mixed-Distribution Evaluation Summary

Generated (UTC): {_utc_now()}

## G recovery

{g_manifest.get('status')}

## F1 matrix

```
{pivot_str}
```

## Primary endpoint (Mixed F − v1.0)

{bootstrap.get('mixed|F_v1.59_vs_v1.0')}

## Note

This evaluation is **not** Experiment G and does not alter Experiment G conclusions.
"""
    (REPORT_DIR / "experiment_summary.md").write_text(md, encoding="utf-8")

    config = {
        "threshold": THRESHOLD,
        "bootstrap_b": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "mixed_seed": MIXED_SEED,
        "models": list(metrics_df["model"].unique()),
        "g_recovery": g_manifest.get("status"),
    }
    (REPORT_DIR / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def run_full_evaluation() -> dict[str, Any]:
    """Execute all three phases in order."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    phase1 = run_phase1_freeze()
    logger.info("Phase 1 complete — datasets frozen")
    g_manifest = recover_final_g_candidate()
    logger.info("Phase 2 complete — G recovery: %s", g_manifest.get("status"))
    phase3 = run_phase3_scoring(g_manifest)
    logger.info("Phase 3 complete — models scored")
    return {"phase1": phase1, "g_recovery": g_manifest, "phase3": phase3}
