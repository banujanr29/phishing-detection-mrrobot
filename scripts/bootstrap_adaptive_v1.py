"""Bootstrap adaptive deployment v1.0 from the FE v2 XGBoost champion.

Does not retrain. Writes VersionManager-compatible artefacts under
``models/deployed/`` with a single authoritative estimator:

* ``current_model.joblib`` — authoritative deployed model
* ``champion.joblib`` — identical mirror (byte copy) of ``current_model.joblib``

The official supervised ``ModelBundle`` remains at
``models/tuned/XGBoost/model_bundle.joblib`` for provenance; adaptive serving
must use ``VersionManager.get_current_model()``.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src.ml.adaptive.config import (
    ADAPTIVE_MODEL_FAMILY,
    ARCHIVE_MODEL_DIR,
    AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
    DEPLOYED_MODEL_DIR,
    DEPLOYED_MODEL_MIRROR_ARTEFACT,
    INITIAL_MODEL_VERSION,
    KS_ALPHA,
    PERFORMANCE_DROP_THRESHOLD,
    PSI_THRESHOLD,
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
    WINDOW_SIZE,
)
from src.ml.adaptive.version_manager import VersionManager
from src.ml.constants import (
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    TRAIN_CSV_PATH,
)
from src.ml.evaluation import load_and_validate_champion

SOURCE_BUNDLE = (
    PROJECT_ROOT / "models" / "tuned" / "XGBoost" / "model_bundle.joblib"
)
EVAL_METRICS = (
    PROJECT_ROOT / "reports" / "evaluation" / "evaluation_metrics.json"
)


def main() -> None:
    if not SOURCE_BUNDLE.exists():
        raise FileNotFoundError(SOURCE_BUNDLE)

    deployed = Path(DEPLOYED_MODEL_DIR)
    archive = Path(ARCHIVE_MODEL_DIR)
    deployed.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)

    bundle, validation = load_and_validate_champion(
        SOURCE_BUNDLE,
        expected_features=MODEL_FEATURE_COLUMNS,
        expected_model_name="XGBoost",
    )
    if not validation.get("ok"):
        raise RuntimeError(f"Champion validation failed: {validation}")

    vm = VersionManager(deployed_dir=deployed, archive_dir=archive)

    # Authoritative estimator + identical mirror (single deployed authority).
    joblib.dump(bundle.model, vm.current_model_path)
    shutil.copy2(vm.current_model_path, vm.champion_mirror_path)

    # Real PSI baseline from official FE v2 training split (no retrain).
    features = list(MODEL_FEATURE_COLUMNS)
    train = pd.read_csv(TRAIN_CSV_PATH, usecols=features, low_memory=False)
    baseline = train.loc[:, features].copy()
    baseline.to_csv(vm.current_baseline_path, index=False)
    baseline.to_csv(vm.versioned_baseline_path(INITIAL_MODEL_VERSION), index=False)

    metrics: dict = {}
    if EVAL_METRICS.exists():
        payload = json.loads(EVAL_METRICS.read_text(encoding="utf-8"))
        m = payload.get("metrics", {})
        metrics = {
            "accuracy": m.get("accuracy"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
            "f1_score": m.get("f1"),
            "roc_auc": m.get("roc_auc"),
            "pr_auc": m.get("pr_auc"),
            "source": "reports/evaluation/evaluation_metrics.json",
            "split": "test",
        }

    now = datetime.now(timezone.utc).isoformat()
    source_rel = str(SOURCE_BUNDLE.relative_to(PROJECT_ROOT)).replace("\\", "/")

    metadata = {
        "version": INITIAL_MODEL_VERSION,
        "previous_version": None,
        "deployment_time": now,
        "deployment_timestamp": now,
        "deployment_status": "production",
        "model_name": bundle.model_name,
        "model_family": ADAPTIVE_MODEL_FAMILY,
        "feature_engineering_contract": REQUIRED_FEATURE_ENGINEERING_CONTRACT,
        "feature_matrix_version": REQUIRED_FEATURE_MATRIX_VERSION,
        "catalog_version": bundle.metadata.get("catalog_version", "2.0.0"),
        "source_model_path": source_rel,
        "metrics": metrics,
        "feature_columns": features,
        "training_size": int(len(baseline)),
        "adaptive_sample_count": 0,
        "base_training_sample_count": int(len(baseline)),
        "window_size": int(WINDOW_SIZE),
        "psi_threshold": float(PSI_THRESHOLD),
        "ks_alpha": float(KS_ALPHA),
        "performance_drop_threshold": float(PERFORMANCE_DROP_THRESHOLD),
        "promotion_reason": {
            "type": "bootstrap",
            "note": "Initial adaptive deployment from FE v2 supervised champion.",
            "no_retrain": True,
        },
        "baseline_distribution_path": str(vm.current_baseline_path),
        "model_path": str(vm.current_model_path),
        "authoritative_model_artefact": AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
        "deployed_model_mirror_artefact": DEPLOYED_MODEL_MIRROR_ARTEFACT,
        "uses_scaling": bool(bundle.uses_scaling),
        "role": "adaptive_deployed_v1.0_bootstrap",
    }

    vm.current_metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    loaded_vm = VersionManager(deployed_dir=deployed, archive_dir=archive)
    md = loaded_vm.get_current_metadata()
    estimator = loaded_vm.get_current_model()
    mirror = joblib.load(loaded_vm.champion_mirror_path)
    baseline_df = loaded_vm.get_current_baseline()

    print("=== Deployment directory tree ===")
    for path in sorted(deployed.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(PROJECT_ROOT)}  ({path.stat().st_size} bytes)")
    print(f"  {archive.relative_to(PROJECT_ROOT)}/  (exists={archive.exists()})")

    print("\n=== metadata.json (VersionManager-normalised) ===")
    print(json.dumps(md, indent=2))

    print("\n=== Load confirmation ===")
    print(
        f"Authoritative model: {type(estimator).__name__} "
        f"predict={hasattr(estimator, 'predict')}"
    )
    print(
        f"Mirror model: {type(mirror).__name__} "
        f"predict={hasattr(mirror, 'predict')}"
    )
    print(
        "Authority/mirror sizes equal: "
        f"{vm.current_model_path.stat().st_size == vm.champion_mirror_path.stat().st_size}"
    )
    print(f"VersionManager metadata version: {md['version']}")
    print(f"model_family: {md.get('model_family')}")
    print(f"FE contract: {md.get('feature_engineering_contract')}")
    print(f"PSI baseline rows×cols: {baseline_df.shape}")
    print("BOOTSTRAP_OK")


if __name__ == "__main__":
    main()
