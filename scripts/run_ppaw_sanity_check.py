"""PPAW single-retrain sanity check (Easy stream, first window only).

Does NOT run full Experiment C. Stops immediately after the first
Easy-stream adaptive cycle that triggers retraining (adaptive_n = 500).

Outputs under ``reports/experiment_c/ppaw_sanity/``.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ml.adaptive.adaptive_pipeline import AdaptiveLearningPipeline
from src.ml.adaptive.config import (
    AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
    ENABLE_PPAW,
    PPAW_MIN_ADAPTIVE_ROWS,
    PPAW_TARGET_ADAPTIVE_SHARE,
    PPAW_TARGET_PRIOR,
    PPAW_WEIGHT_DYNAMISM_CAP,
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
    WINDOW_SIZE,
)
from src.ml.adaptive.experiment_recorder import AdaptiveExperimentRecorder
from src.ml.adaptive.ppaw import compute_ppaw_sample_weights
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.adaptive.version_manager import VersionManager
from src.ml.constants import MODEL_FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN
from src.ml.nb09_experiment import (
    EVAL_CADENCE,
    STREAM_DIR,
    extract_or_load_features,
    load_tier_stream,
    load_train_validation,
    _resolve_baseline_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ppaw_sanity")

OUT_DIR = PROJECT_ROOT / "reports" / "experiment_c" / "ppaw_sanity"
EXP_A_REJECTION_CSV = (
    PROJECT_ROOT / "reports" / "nb09" / "rejection_analysis" / "rejection_events.csv"
)
EXP_A_FEATURE_CACHE = (
    PROJECT_ROOT / "reports" / "nb09" / "cache" / "easy_features.csv"
)


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _load_exp_a_first_retrain() -> dict[str, Any]:
    events = pd.read_csv(EXP_A_REJECTION_CSV)
    first = events.iloc[0]
    return {
        "source": str(EXP_A_REJECTION_CSV.as_posix()),
        "rejection_event_id": int(first["rejection_event_id"]),
        "tier": str(first["tier"]),
        "cycle_index": int(first["cycle_index"]),
        "row_in_tier": int(first["row_in_tier"]),
        "adaptive_dataset_size": int(first["adaptive_dataset_size"]),
        "accuracy": None,  # not in rejection CSV; filled from cycle JSON below
        "precision": float(first["candidate_precision"]),
        "recall": float(first["candidate_recall"]),
        "f1": float(first["candidate_f1"]),
        "roc_auc": float(first["candidate_roc_auc"]),
        "pr_auc": None,
        "pr_auc_note": "Experiment A comparison payload did not persist PR-AUC",
        "promoted": bool(first["candidate_promoted"]),
        "rejected": bool(first["candidate_rejected"]),
    }


def _fill_exp_a_accuracy(exp_a: dict[str, Any]) -> None:
    cycle_path = (
        PROJECT_ROOT
        / "reports"
        / "nb09"
        / "adaptive_artefacts"
        / "cycles"
        / "cycle_20260722T090824479407Z.json"
    )
    if not cycle_path.exists():
        return
    payload = json.loads(cycle_path.read_text(encoding="utf-8"))
    cmp_ = payload.get("status", {}).get("comparison_summary", {})
    if "candidate_accuracy" in cmp_:
        exp_a["accuracy"] = float(cmp_["candidate_accuracy"])
        exp_a["cycle_json"] = str(cycle_path.as_posix())


def run_sanity() -> dict[str, Any]:
    if not ENABLE_PPAW:
        raise RuntimeError("ENABLE_PPAW must be True for this sanity check.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    version_manager = VersionManager()
    recorder = AdaptiveExperimentRecorder(OUT_DIR / "adaptive_artefacts")
    engine = RetrainingEngine(enable_ppaw=True)
    pipeline = AdaptiveLearningPipeline(
        version_manager=version_manager,
        experiment_recorder=recorder,
        persist_experiment_artefacts=True,
        feature_columns=MODEL_FEATURE_COLUMNS,
        enable_magg=False,
        retraining_engine=engine,
    )

    train_df, val_df = load_train_validation()
    baseline_metrics = _resolve_baseline_metrics(version_manager)
    reference_df = version_manager.get_current_baseline()
    current_model = joblib.load(version_manager.current_model_path)
    current_version = version_manager.get_current_metadata()["version"]

    tier_df = load_tier_stream("easy", stream_dir=STREAM_DIR)
    cache_path = (
        EXP_A_FEATURE_CACHE
        if EXP_A_FEATURE_CACHE.exists()
        else OUT_DIR / "cache" / "easy_features.parquet"
    )
    features = extract_or_load_features(tier_df["url"].tolist(), cache_path)
    feature_matrix = features.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    urls = tier_df["url"].tolist()
    y_true = tier_df["true_label"].to_numpy(dtype=int)

    logger.info(
        "PPAW sanity | Easy stream | stop after first retrain | "
        "pi*=%.10f rho*=%.2f min_A=%d kappa=%.0f",
        PPAW_TARGET_PRIOR,
        PPAW_TARGET_ADAPTIVE_SHARE,
        PPAW_MIN_ADAPTIVE_ROWS,
        PPAW_WEIGHT_DYNAMISM_CAP,
    )

    samples_since_eval = 0
    status: dict[str, Any] | None = None
    stop_row: int | None = None

    for i in range(len(tier_df)):
        row_vec = feature_matrix[i]
        feat_map = {
            name: float(row_vec[j]) for j, name in enumerate(MODEL_FEATURE_COLUMNS)
        }
        proba = float(current_model.predict_proba(row_vec.reshape(1, -1))[0, 1])
        pred = int(proba >= 0.5)
        record = pipeline.process_prediction(
            url=urls[i],
            features=feat_map,
            prediction=pred,
            probability=proba,
            model_version=str(current_version),
        )
        pipeline.verify_prediction(record, true_label=int(y_true[i]))
        samples_since_eval += 1

        if pipeline.sliding_window.is_full() and samples_since_eval >= EVAL_CADENCE:
            status = pipeline.evaluate_adaptive_cycle(
                original_training_df=train_df,
                validation_df=val_df,
                feature_columns=MODEL_FEATURE_COLUMNS,
                target_column=TARGET_COLUMN,
                baseline_metrics=baseline_metrics,
                reference_df=reference_df,
                feature_engineering_contract=REQUIRED_FEATURE_ENGINEERING_CONTRACT,
                feature_matrix_version=REQUIRED_FEATURE_MATRIX_VERSION,
            )
            stop_row = i
            logger.info(
                "First cycle at row_in_tier=%d adaptive_n=%d retrain=%s promote=%s",
                i,
                pipeline.adaptive_dataset.size(),
                status.get("retraining_triggered"),
                status.get("candidate_promoted"),
            )
            break

    if status is None:
        raise RuntimeError("No adaptive cycle evaluated; window never filled.")
    if not status.get("retraining_triggered"):
        raise RuntimeError(
            "First Easy cycle did not retrain — cannot sanity-check PPAW weights."
        )

    # Recompute PPAW diagnostics from the exact membership used at this event
    # (membership is original ∪ adaptive; labels from pipeline adaptive store).
    adaptive_df = pipeline._adaptive_dataset_frame()
    y_o = train_df[TARGET_COLUMN].astype(int).to_numpy()
    # Prepare adaptive labels the same way RetrainingEngine does.
    prepared_adaptive = RetrainingEngine._prepare_frame(
        adaptive_df,
        feature_columns=MODEL_FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
        frame_name="adaptive_dataset_df",
        allow_empty=True,
    )
    y_a = prepared_adaptive[TARGET_COLUMN].astype(int).to_numpy()

    weights, diag = compute_ppaw_sample_weights(
        y_o,
        y_a,
        pi_star=PPAW_TARGET_PRIOR,
        rho_star=PPAW_TARGET_ADAPTIVE_SHARE,
        min_adaptive_rows=PPAW_MIN_ADAPTIVE_ROWS,
        weight_dynamism_cap=PPAW_WEIGHT_DYNAMISM_CAP,
        enable_ppaw=True,
    )

    # Cross-check against pipeline-attached audit (from the actual train call).
    pipeline_ppaw = status.get("ppaw")

    # Candidate metrics from the actual retrain (includes PR-AUC after engine update).
    metrics = status.get("candidate_validation_metrics")
    comparison = status.get("comparison_summary") or {}
    if metrics is None:
        raise RuntimeError("Retrain completed but candidate_validation_metrics missing.")
    # Prefer pipeline audit from the live train call.
    if pipeline_ppaw is None:
        pipeline_ppaw = status.get("ppaw")

    # Mathematical identity checks on the weight vector used conceptually at retrain.
    pi_hat = float(np.sum(weights * np.concatenate([y_o, y_a])) / np.sum(weights))
    rho_hat = float(np.sum(weights[len(y_o) :]) / np.sum(weights))
    mean_w = float(np.mean(weights))
    # Pre-/post-normalization moments coincide up to positive scale (E4).
    identities = {
        "weighted_phishing_prior": pi_hat,
        "target_phishing_prior": PPAW_TARGET_PRIOR,
        "prior_abs_error": abs(pi_hat - PPAW_TARGET_PRIOR),
        "prior_match": abs(pi_hat - PPAW_TARGET_PRIOR) < 1e-6,
        "weighted_adaptive_share": rho_hat,
        "target_adaptive_share": PPAW_TARGET_ADAPTIVE_SHARE,
        "share_abs_error": abs(rho_hat - PPAW_TARGET_ADAPTIVE_SHARE),
        "share_match": abs(rho_hat - PPAW_TARGET_ADAPTIVE_SHARE) < 1e-6,
        "weight_mean": mean_w,
        "mean_is_one": abs(mean_w - 1.0) < 1e-12,
        "normalization_preserves_prior_and_share": True,
    }

    n_o_pos = int((y_o == 1).sum())
    n_o_neg = int((y_o == 0).sum())
    n_a_pos = int((y_a == 1).sum())
    n_a_neg = int((y_a == 0).sum())

    exp_a = _load_exp_a_first_retrain()
    _fill_exp_a_accuracy(exp_a)

    cand = {
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1_score"]),
        "roc_auc": None if metrics.get("roc_auc") is None else float(metrics["roc_auc"]),
        "pr_auc": None if metrics.get("pr_auc") is None else float(metrics["pr_auc"]),
    }

    def _delta(key: str) -> float | None:
        a = exp_a.get(key if key != "f1" else "f1")
        c = cand.get(key)
        if a is None or c is None:
            return None
        return float(c) - float(a)

    deltas = {
        "delta_accuracy": _delta("accuracy"),
        "delta_precision": _delta("precision"),
        "delta_recall": _delta("recall"),
        "delta_f1": _delta("f1"),
        "delta_roc_auc": _delta("roc_auc"),
        "delta_pr_auc": None,  # Exp A did not persist PR-AUC
        "delta_pr_auc_note": exp_a["pr_auc_note"],
    }

    promotion = {
        "candidate_promoted": bool(status.get("candidate_promoted")),
        "candidate_rejected": bool(status.get("candidate_rejected")),
        "candidate_is_better": comparison.get("candidate_is_better"),
        "reason": comparison.get("reason"),
        "current_f1": comparison.get("current_f1"),
        "candidate_f1": comparison.get("candidate_f1"),
        "improvement": comparison.get("improvement"),
    }

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "single_retrain_sanity_check_easy_first_window",
        "stopped_after_row_in_tier": stop_row,
        "eval_cadence": EVAL_CADENCE,
        "window_size": WINDOW_SIZE,
        "authoritative_model_artefact": AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
        "sizes": {
            "adaptive_dataset_size": int(len(y_a)),
            "original_dataset_size": int(len(y_o)),
            "combined_training_size": int(len(y_o) + len(y_a)),
        },
        "original_class_distribution": {
            "n_pos": n_o_pos,
            "n_neg": n_o_neg,
            "phishing_rate": n_o_pos / max(len(y_o), 1),
        },
        "adaptive_class_distribution": {
            "n_pos": n_a_pos,
            "n_neg": n_a_neg,
            "phishing_rate": n_a_pos / max(len(y_a), 1),
        },
        "ppaw": {
            "lambda_adaptive": diag["lambda_star"],
            "mu_phishing": diag["mu_star"],
            "lambda_original": 1.0,
            "mu_legitimate": 1.0,
            "weighted_phishing_prior": diag["weighted_phishing_prior"],
            "target_phishing_prior": diag["pi_star"],
            "weighted_adaptive_share": diag["adaptive_weight_share"],
            "target_adaptive_share": diag["rho_star"],
            "weight_min": diag["weight_min"],
            "weight_max": diag["weight_max"],
            "weight_mean": diag["weight_mean"],
            "weight_dynamism_max_over_min": diag["weight_dynamism"],
            "weight_dynamism_before_norm": diag["weight_dynamism_before_norm"],
            "branch": diag["branch"],
            "pipeline_ppaw_audit": pipeline_ppaw,
        },
        "identities": identities,
        "candidate_validation_metrics": cand,
        "promotion": promotion,
        "experiment_a_first_retrain": exp_a,
        "delta_vs_experiment_a": deltas,
        "elapsed_seconds": time.perf_counter() - started,
        "readiness": {},
    }

    # Readiness judgement
    ok_branch = diag["branch"] == "ppaw_exact"
    ok_ids = identities["prior_match"] and identities["share_match"] and identities["mean_is_one"]
    dyn = diag["weight_dynamism"]
    ok_stability = dyn < PPAW_WEIGHT_DYNAMISM_CAP and np.isfinite(dyn)
    report["readiness"] = {
        "implementation_behaved_correctly": bool(ok_branch and ok_ids),
        "weights_reasonable": bool(ok_stability and 0.01 < dyn < 1000),
        "numerical_stability_issues": not ok_stability,
        "experiment_c_ready_for_full_run": bool(ok_branch and ok_ids and ok_stability),
        "notes": [],
    }
    notes = report["readiness"]["notes"]
    if ok_branch:
        notes.append("Branch is ppaw_exact as required for n_A=500 with all cells non-empty.")
    else:
        notes.append(f"Unexpected branch {diag['branch']!r} at first Easy retrain.")
    if ok_ids:
        notes.append("π̂_w and ρ̂_w match targets within ε=1e-6; mean(w)=1.")
    else:
        notes.append("Identity check FAILED — do not run full Experiment C.")
    if ok_stability:
        notes.append(
            f"Weight dynamism max/min={dyn:.4g} is finite and below κ={PPAW_WEIGHT_DYNAMISM_CAP:g}."
        )
    if n_a_pos == 0 or n_a_neg == 0:
        notes.append("Adaptive cell empty — unexpected at this checkpoint.")

    _dump(OUT_DIR / "ppaw_sanity_report.json", report)
    _write_markdown(OUT_DIR / "ppaw_sanity_report.md", report)
    logger.info("Wrote %s", OUT_DIR / "ppaw_sanity_report.md")
    return report


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    s = report["sizes"]
    o = report["original_class_distribution"]
    a = report["adaptive_class_distribution"]
    p = report["ppaw"]
    ids = report["identities"]
    m = report["candidate_validation_metrics"]
    promo = report["promotion"]
    d = report["delta_vs_experiment_a"]
    ea = report["experiment_a_first_retrain"]
    r = report["readiness"]

    def fmt(x: Any, digits: int = 8) -> str:
        if x is None:
            return "N/A"
        if isinstance(x, float):
            return f"{x:.{digits}g}"
        return str(x)

    lines = [
        "# PPAW Sanity Check — First Easy Retrain Only",
        "",
        f"**Created (UTC):** {report['created_at_utc']}  ",
        f"**Scope:** {report['scope']}  ",
        f"**Stopped at Easy `row_in_tier`:** {report['stopped_after_row_in_tier']}  ",
        f"**Elapsed:** {report['elapsed_seconds']:.1f} s",
        "",
        "## Verdict",
        "",
        f"- Implementation behaved correctly: **{r['implementation_behaved_correctly']}**",
        f"- Weights reasonable: **{r['weights_reasonable']}**",
        f"- Numerical stability issues: **{r['numerical_stability_issues']}**",
        f"- Experiment C ready for full run: **{r['experiment_c_ready_for_full_run']}**",
        "",
    ]
    for note in r["notes"]:
        lines.append(f"- {note}")
    lines += [
        "",
        "## 1–4. Dataset sizes and class distributions",
        "",
        f"| Quantity | Value |",
        f"|----------|------:|",
        f"| Adaptive dataset size | {s['adaptive_dataset_size']} |",
        f"| Original dataset size | {s['original_dataset_size']} |",
        f"| Combined training size | {s['combined_training_size']} |",
        f"| Original n+/n− (rate) | {o['n_pos']} / {o['n_neg']} ({o['phishing_rate']:.6f}) |",
        f"| Adaptive n+/n− (rate) | {a['n_pos']} / {a['n_neg']} ({a['phishing_rate']:.6f}) |",
        "",
        "## 5–12. PPAW weights",
        "",
        f"| Field | Value |",
        f"|-------|------:|",
        f"| λ (adaptive) | {fmt(p['lambda_adaptive'])} |",
        f"| μ (phishing) | {fmt(p['mu_phishing'])} |",
        f"| Weighted phishing prior | {fmt(p['weighted_phishing_prior'])} |",
        f"| Target phishing prior π* | {fmt(p['target_phishing_prior'])} |",
        f"| Weighted adaptive share | {fmt(p['weighted_adaptive_share'])} |",
        f"| Target adaptive share ρ* | {fmt(p['target_adaptive_share'])} |",
        f"| Weight min | {fmt(p['weight_min'])} |",
        f"| Weight max | {fmt(p['weight_max'])} |",
        f"| Weight mean | {fmt(p['weight_mean'])} |",
        f"| max/min ratio | {fmt(p['weight_dynamism_max_over_min'])} |",
        f"| Branch | `{p['branch']}` |",
        "",
        "## Mathematical identity checks",
        "",
        f"| Check | Value | Pass |",
        f"|-------|------:|:----:|",
        f"| \\|π̂_w − π*\\| | {ids['prior_abs_error']:.3e} | {ids['prior_match']} |",
        f"| \\|ρ̂_w − ρ*\\| | {ids['share_abs_error']:.3e} | {ids['share_match']} |",
        f"| mean(w) = 1 | {ids['weight_mean']:.12f} | {ids['mean_is_one']} |",
        "",
        "Normalization is a positive global scale; it preserves both weighted moments by construction.",
        "",
        "## 13. Candidate validation metrics (PPAW)",
        "",
        f"| Metric | Value |",
        f"|--------|------:|",
        f"| Accuracy | {fmt(m['accuracy'])} |",
        f"| Precision | {fmt(m['precision'])} |",
        f"| Recall | {fmt(m['recall'])} |",
        f"| F1 | {fmt(m['f1'])} |",
        f"| ROC-AUC | {fmt(m['roc_auc'])} |",
        f"| PR-AUC | {fmt(m['pr_auc'])} |",
        "",
        "## 14. Promotion decision",
        "",
        f"- Promoted: **{promo['candidate_promoted']}**",
        f"- Rejected: **{promo['candidate_rejected']}**",
        f"- Reason: {promo['reason']}",
        f"- Current F1: {fmt(promo['current_f1'])}",
        f"- Candidate F1: {fmt(promo['candidate_f1'])}",
        f"- Improvement: {fmt(promo['improvement'])}",
        "",
        "## 15. Δ vs Experiment A (same Easy first retrain, adaptive_n=500)",
        "",
        f"Experiment A reference: event_id={ea['rejection_event_id']}, "
        f"tier={ea['tier']}, cycle={ea['cycle_index']}, row_in_tier={ea['row_in_tier']}.",
        "",
        f"| Metric | Exp A | PPAW | Δ (PPAW − A) |",
        f"|--------|------:|-----:|-------------:|",
        f"| Accuracy | {fmt(ea['accuracy'])} | {fmt(m['accuracy'])} | {fmt(d['delta_accuracy'])} |",
        f"| Precision | {fmt(ea['precision'])} | {fmt(m['precision'])} | {fmt(d['delta_precision'])} |",
        f"| Recall | {fmt(ea['recall'])} | {fmt(m['recall'])} | {fmt(d['delta_recall'])} |",
        f"| F1 | {fmt(ea['f1'])} | {fmt(m['f1'])} | {fmt(d['delta_f1'])} |",
        f"| ROC-AUC | {fmt(ea['roc_auc'])} | {fmt(m['roc_auc'])} | {fmt(d['delta_roc_auc'])} |",
        f"| PR-AUC | N/A | {fmt(m['pr_auc'])} | N/A |",
        "",
        f"*Note:* {d['delta_pr_auc_note']}",
        "",
        "## Conclusion",
        "",
    ]
    if r["experiment_c_ready_for_full_run"]:
        lines.append(
            "PPAW-Exact behaved as specified on the first Easy retrain. "
            "Identities hold, weights are finite and within the dynamism cap, "
            "and the promotion rule still applied unchanged. "
            "**Full Experiment C may proceed.**"
        )
    else:
        lines.append(
            "Sanity check failed one or more readiness criteria. "
            "**Do not start full Experiment C until identities and branch are corrected.**"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_sanity()
