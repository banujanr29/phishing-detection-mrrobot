"""Migrate the project to Feature Engineering v2 (URL canonicalization).

Steps:
1. Archive FE v1 ML splits and champion bundle (do not delete source v1 matrix).
2. Rebuild ``url_features_v2.csv`` from the frozen master via Catalog FE.
3. Recreate ``datasets/ml/*`` with the NB05 split protocol.
4. Retrain baselines (NB06), retune candidates (NB07), evaluate champion (NB08).
5. Write a migration summary under ``reports/feature-engineering/``.

Does not modify the master dataset, NB01–NB03, adaptive business logic, or
the 18 Approved feature names.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.feature_engineering import (
    APPROVED_MODEL_FEATURES,
    EXPECTED_FEATURE_MATRIX_COLUMNS,
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_FILENAME,
    FEATURE_MATRIX_VERSION,
    build_feature_matrix,
    compute_feature_statistics,
    validate_feature_schema,
)
from src.feature_engineering.constants import FEATURE_MATRIX_V1_FILENAME
from src.ml.baselines import get_baseline_models
from src.ml.constants import (
    CATALOG_VERSION,
    DEMO_STREAM_CSV_PATH,
    FEATURE_MATRIX_CSV_PATH,
    ML_DATA_DIR,
    ML_FE_V1_DATA_DIR,
    ML_PACKAGE_VERSION,
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    TUNED_MODEL_DIR,
    TUNED_MODEL_FE_V1_DIR,
    TUNING_CV_FOLDS,
    TUNING_N_ITER,
    TUNING_N_JOBS,
    TUNING_SCORING,
    VALIDATION_CSV_PATH,
)
from src.ml.data import load_ml_datasets
from src.ml.evaluation import evaluate_bundle, load_and_validate_champion
from src.ml.explainability import build_shap_artefacts, sample_frame_for_shap
from src.ml.io import (
    save_baseline_experiment,
    save_evaluation_experiment,
    save_model_bundle,
    save_tuning_experiment,
    slugify_model_name,
)
from src.ml.train_eval import run_baselines
from src.ml.tuning import (
    build_baseline_vs_tuned_table,
    run_tuning_suite,
    select_champion,
)

ROOT = PROJECT_ROOT
MASTER_CSV = ROOT / "datasets" / "processed" / "urls" / "url_dataset_processed.csv"
FE_REPORT_DIR = ROOT / "reports" / "feature-engineering"
DATASET_REPORT_DIR = ROOT / "reports" / "dataset"
BOOLEAN_FEATURE_COLUMNS = (
    "has_at_symbol",
    "has_ip_address",
    "kw_login",
    "kw_verify",
    "kw_secure",
    "kw_account",
    "kw_update",
    "kw_bank",
    "kw_password",
)
DEMO_SIZE = 1_000
SHAP_SAMPLE_SIZE = 2_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("migrate_fe_v2")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def archive_v1_artefacts() -> dict[str, str]:
    """Copy FE v1 ML splits and champion bundle to archive locations."""
    actions: dict[str, str] = {}
    ML_FE_V1_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train.csv", "validation.csv", "test.csv", "demo_stream.csv"):
        src = ML_DATA_DIR / name
        dst = ML_FE_V1_DATA_DIR / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            actions[str(dst)] = "copied_from_ml"
        elif dst.exists():
            actions[str(dst)] = "already_present"

    v1_matrix = ROOT / "datasets" / "processed" / "urls" / FEATURE_MATRIX_V1_FILENAME
    actions[str(v1_matrix)] = "preserved" if v1_matrix.exists() else "MISSING"

    champ_src = TUNED_MODEL_DIR / "LightGBM"  # FE v1 historical champion family
    champ_dst = TUNED_MODEL_FE_V1_DIR / "LightGBM"
    if champ_src.exists():
        champ_dst.parent.mkdir(parents=True, exist_ok=True)
        if champ_dst.exists():
            actions[str(champ_dst)] = "already_present"
        else:
            shutil.copytree(champ_src, champ_dst)
            actions[str(champ_dst)] = "copied_from_tuned"
    return actions


def regenerate_feature_matrix() -> pd.DataFrame:
    """Rebuild url_features_v2.csv from the frozen master."""
    if not MASTER_CSV.exists():
        raise FileNotFoundError(MASTER_CSV)
    logger.info("Loading master from %s", MASTER_CSV)
    master = pd.read_csv(MASTER_CSV, usecols=["url", "label", "source"], low_memory=False)
    logger.info("Building FE v2 matrix for %d rows…", len(master))
    started = time.perf_counter()
    matrix = build_feature_matrix(master, validate=False)
    # Ensure boolean flags are int 0/1 like NB05.
    for col in BOOLEAN_FEATURE_COLUMNS:
        matrix[col] = matrix[col].astype(bool).astype("int64")
    matrix = matrix.loc[:, list(EXPECTED_FEATURE_MATRIX_COLUMNS)]
    elapsed = time.perf_counter() - started
    logger.info("FE v2 extraction finished in %.1fs", elapsed)

    schema = validate_feature_schema(matrix)
    if not schema.get("passed", False):
        raise RuntimeError(f"Feature schema validation failed: {schema.get('errors')}")

    FEATURE_MATRIX_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(FEATURE_MATRIX_CSV_PATH, index=False)
    logger.info("Wrote %s", FEATURE_MATRIX_CSV_PATH)

    FE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stats_df = compute_feature_statistics(matrix)
    summary = {
        "created_at_utc": _utc(),
        "catalog_version": CATALOG_VERSION,
        "feature_matrix_version": FEATURE_MATRIX_VERSION,
        "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
        "feature_matrix_filename": FEATURE_MATRIX_FILENAME,
        "n_rows": int(len(matrix)),
        "n_columns": int(matrix.shape[1]),
        "extraction_seconds": elapsed,
        "approved_features": list(APPROVED_MODEL_FEATURES),
        "master_path": str(MASTER_CSV.relative_to(ROOT)),
        "output_path": str(FEATURE_MATRIX_CSV_PATH.relative_to(ROOT)),
        "historical_v1_filename": FEATURE_MATRIX_V1_FILENAME,
    }
    (FE_REPORT_DIR / "extraction_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    stats_df.to_csv(FE_REPORT_DIR / "feature_statistics.csv", index=False)
    (FE_REPORT_DIR / "feature_statistics.json").write_text(
        stats_df.to_json(orient="records", indent=2),
        encoding="utf-8",
    )
    (FE_REPORT_DIR / "validation_report.json").write_text(
        json.dumps({"schema": schema, "passed": True}, indent=2, default=str),
        encoding="utf-8",
    )
    return matrix


def regenerate_ml_splits(features_df: pd.DataFrame) -> dict[str, Any]:
    """NB05 stratified demo hold-out then 80/10/10 on remaining."""
    ML_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if len(features_df) <= DEMO_SIZE:
        raise ValueError("Dataset too small for demo hold-out.")

    demo_df, remaining_df = train_test_split(
        features_df,
        train_size=DEMO_SIZE,
        stratify=features_df["label"],
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    train_df, temp_df = train_test_split(
        remaining_df,
        train_size=0.8,
        stratify=remaining_df["label"],
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    splits = {
        "demo_stream": demo_df.reset_index(drop=True),
        "train": train_df.reset_index(drop=True),
        "validation": validation_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }
    paths = {
        "demo_stream": DEMO_STREAM_CSV_PATH,
        "train": TRAIN_CSV_PATH,
        "validation": VALIDATION_CSV_PATH,
        "test": TEST_CSV_PATH,
    }
    for name, frame in splits.items():
        frame.to_csv(paths[name], index=False)
        logger.info("Wrote %s (%d rows)", paths[name], len(frame))

    # Exclusivity check
    seen: dict[str, str] = {}
    for name, frame in splits.items():
        for url in frame["url"].astype(str):
            if url in seen:
                raise ValueError(f"URL overlap between {seen[url]} and {name}")
            seen[url] = name

    summary = {
        "created_at_utc": _utc(),
        "notebook": "05_dataset_preparation.ipynb (regenerated by migrate_fe_v2_canonical.py)",
        "feature_matrix_version": FEATURE_MATRIX_VERSION,
        "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
        "input_path": str(FEATURE_MATRIX_CSV_PATH.relative_to(ROOT)),
        "random_state": RANDOM_STATE,
        "split_method": "stratified_holdout_demo_then_train_test_split_80_10_10_on_remaining",
        "dataset_sizes": {k: int(len(v)) for k, v in splits.items()}
        | {
            "original": int(len(features_df)),
            "remaining_after_demo": int(len(remaining_df)),
        },
        "historical_fe_v1_splits": str(ML_FE_V1_DATA_DIR.relative_to(ROOT)),
    }
    DATASET_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (DATASET_REPORT_DIR / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (DATASET_REPORT_DIR / "dataset_statistics.json").write_text(
        json.dumps(
            {
                "created_at_utc": _utc(),
                "feature_matrix_version": FEATURE_MATRIX_VERSION,
                "n_features": len(MODEL_FEATURE_COLUMNS),
                "splits": {k: int(len(v)) for k, v in splits.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def retrain_baselines() -> list[Any]:
    dataset = load_ml_datasets(development_mode=False)
    models = get_baseline_models(random_state=RANDOM_STATE)
    results = run_baselines(
        models,
        dataset,
        evaluate_splits=("validation",),
    )
    save_baseline_experiment(results, split_name="validation")
    # Provenance sidecar for FE v2
    sidecar = {
        "created_at_utc": _utc(),
        "feature_matrix_version": FEATURE_MATRIX_VERSION,
        "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
        "catalog_version": CATALOG_VERSION,
        "ml_package_version": ML_PACKAGE_VERSION,
        "migration": "fe_v2_canonical",
    }
    (ROOT / "reports" / "baselines" / "fe_v2_provenance.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )
    return results


def retune_and_save_champion() -> Path:
    dataset = load_ml_datasets(development_mode=False)
    tuning_results = run_tuning_suite(
        dataset,
        n_iter=TUNING_N_ITER,
        cv=TUNING_CV_FOLDS,
        scoring=TUNING_SCORING,
        random_state=RANDOM_STATE,
        n_jobs=TUNING_N_JOBS,
    )
    comparison = build_baseline_vs_tuned_table(tuning_results)
    champion = select_champion(tuning_results)
    save_tuning_experiment(
        tuning_results,
        comparison_table=comparison,
        champion_name=champion.model_name,
    )
    (ROOT / "reports" / "tuning" / "fe_v2_provenance.json").write_text(
        json.dumps(
            {
                "created_at_utc": _utc(),
                "feature_matrix_version": FEATURE_MATRIX_VERSION,
                "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
                "champion": champion.model_name,
                "best_cv_f1": champion.best_cv_f1,
                "migration": "fe_v2_canonical",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    bundle_dir = TUNED_MODEL_DIR / slugify_model_name(champion.model_name)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    path = save_model_bundle(
        champion.run_result,
        path=bundle_dir / "model_bundle.joblib",
        extra_metadata={
            "notebook": "07_hyperparameter_tuning.ipynb",
            "notebook_version": "2.0.0",
            "role": "fe_v2_canonical_champion",
            "best_params": champion.best_params,
            "best_cv_f1": champion.best_cv_f1,
            "search_time_seconds": champion.search_time_seconds,
            "selection_protocol": [
                "validation_f1",
                "validation_pr_auc",
                "training_time",
                "deployment_preference",
            ],
            "test_used": False,
            "feature_matrix_version": FEATURE_MATRIX_VERSION,
            "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
            "catalog_version": CATALOG_VERSION,
            "migration": "fe_v2_canonical",
        },
    )
    logger.info("Champion %s saved → %s", champion.model_name, path)
    return path


def evaluate_champion(bundle_path: Path) -> dict[str, Any]:
    from src.ml.evaluation import build_error_analysis, build_prediction_table
    from src.ml.visualization import (
        plot_confusion_matrix,
        plot_precision_recall_curve,
        plot_roc_curve,
    )

    dataset = load_ml_datasets(development_mode=False)
    # Identity columns for prediction table
    test_csv = pd.read_csv(TEST_CSV_PATH, usecols=["url", "source", "label"])
    identity_test = test_csv[["url", "source"]]

    bundle, summary = load_and_validate_champion(
        bundle_path,
        expected_features=MODEL_FEATURE_COLUMNS,
        expected_model_name=None,
    )
    test_result = evaluate_bundle(
        bundle,
        dataset.X_test,
        dataset.y_test,
        split_name="test",
        identity=identity_test,
    )
    metrics_row = test_result.to_metrics_row()
    prediction_table = build_prediction_table(test_result)
    error_table = build_error_analysis(test_result)

    fig_cm = plot_confusion_matrix(
        test_result.y_true,
        test_result.y_pred,
        model_name=f"{bundle.model_name} (test, FE v2)",
    )
    fig_roc = plot_roc_curve(
        test_result.y_true,
        test_result.y_prob,
        model_name=f"{bundle.model_name} (test, FE v2)",
    )
    fig_pr = plot_precision_recall_curve(
        test_result.y_true,
        test_result.y_prob,
        model_name=f"{bundle.model_name} (test, FE v2)",
    )

    X_shap, shap_rows = sample_frame_for_shap(
        dataset.X_test,
        dataset.y_test,
        n_samples=min(SHAP_SAMPLE_SIZE, len(dataset.X_test)),
        random_state=RANDOM_STATE,
    )
    shap_artefacts = build_shap_artefacts(
        bundle,
        X_shap,
        y_true=test_result.y_true[shap_rows],
        y_pred=test_result.y_pred[shap_rows],
        y_prob=test_result.y_prob[shap_rows],
    )
    figures = {
        "confusion_matrix": fig_cm,
        "roc_curve": fig_roc,
        "pr_curve": fig_pr,
        **shap_artefacts.figures,
    }
    metrics_payload = {
        "created_at_utc": _utc(),
        "feature_matrix_version": FEATURE_MATRIX_VERSION,
        "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
        "catalog_version": CATALOG_VERSION,
        "ml_package_version": ML_PACKAGE_VERSION,
        "bundle_summary": summary,
        "metrics": test_result.metrics.to_dict(),
        "migration": "fe_v2_canonical",
    }
    report_md = (
        f"# FE v2 Champion Evaluation\n\n"
        f"- Contract: `{FEATURE_ENGINEERING_CONTRACT}`\n"
        f"- Matrix: `{FEATURE_MATRIX_VERSION}`\n"
        f"- Model: {bundle.model_name}\n"
        f"- Test F1: {test_result.metrics.f1:.6f}\n"
        f"- Test PR-AUC: {test_result.metrics.pr_auc}\n"
    )
    save_evaluation_experiment(
        metrics_row=metrics_row,
        metrics_payload=metrics_payload,
        prediction_table=prediction_table,
        error_table=error_table,
        figures=figures,
        shap_importance=shap_artefacts.mean_abs_importance,
        evaluation_report_md=report_md,
    )
    return {
        "metrics": test_result.metrics.to_dict(),
        "bundle_path": str(bundle_path),
        "bundle_summary": summary,
    }


def main() -> None:
    logger.info(
        "Starting FE v2 migration | contract=%s | matrix=%s | ml_package=%s",
        FEATURE_ENGINEERING_CONTRACT,
        FEATURE_MATRIX_VERSION,
        ML_PACKAGE_VERSION,
    )
    archive = archive_v1_artefacts()
    logger.info("Archive actions: %s", archive)

    matrix = regenerate_feature_matrix()
    split_summary = regenerate_ml_splits(matrix)

    logger.info("Retraining baselines (NB06)…")
    retrain_baselines()

    logger.info("Retuning candidates and saving champion (NB07)…")
    bundle_path = retune_and_save_champion()

    logger.info("Final evaluation + SHAP (NB08)…")
    eval_summary = evaluate_champion(bundle_path)

    migration_summary = {
        "created_at_utc": _utc(),
        "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
        "feature_matrix_version": FEATURE_MATRIX_VERSION,
        "catalog_version": CATALOG_VERSION,
        "ml_package_version": ML_PACKAGE_VERSION,
        "archive_actions": archive,
        "feature_matrix_path": str(FEATURE_MATRIX_CSV_PATH.relative_to(ROOT)),
        "split_summary": split_summary,
        "champion_bundle": str(Path(bundle_path).relative_to(ROOT)),
        "test_evaluation": eval_summary["metrics"],
        "notes": [
            "Master dataset unchanged.",
            "FE v1 matrix and archived splits/models retained for ablation.",
            "Adaptive logic unchanged; callers must supply FE v2 feature vectors.",
        ],
    }
    out = FE_REPORT_DIR / "fe_v2_migration_summary.json"
    out.write_text(json.dumps(migration_summary, indent=2, default=str), encoding="utf-8")
    logger.info("Migration complete → %s", out)


if __name__ == "__main__":
    main()
