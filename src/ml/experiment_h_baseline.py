"""Reduced baseline construction for Experiment H (Strategy C)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.constants import MODEL_FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN, TRAIN_CSV_PATH

DATA_DIR = PROJECT_ROOT / "data" / "experiment_h"
REDUCED_PARQUET = DATA_DIR / "reduced_baseline.parquet"
INDICES_CSV = DATA_DIR / "reduced_baseline_indices.csv"
MANIFEST_JSON = DATA_DIR / "reduced_baseline_manifest.json"

REDUCED_TOTAL_ROWS = 200_000
REDUCED_BENIGN_BUDGET = 147_881
REDUCED_PHISHING_ROWS = 52_119
SAMPLING_SEED = 42
SAMPLING_STRATEGY = "C_unique_vector_aware_inverse_frequency"


@dataclass(frozen=True)
class ReducedBaselineSpec:
    total_rows: int = REDUCED_TOTAL_ROWS
    benign_budget: int = REDUCED_BENIGN_BUDGET
    phishing_rows: int = REDUCED_PHISHING_ROWS
    sampling_strategy: str = SAMPLING_STRATEGY
    seed: int = SAMPLING_SEED


def _fe_vector_key(frame: pd.DataFrame) -> pd.Series:
    return frame[list(MODEL_FEATURE_COLUMNS)].astype(str).agg("|".join, axis=1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unique_vector_aware_benign_sample(
    benign_df: pd.DataFrame,
    budget: int,
    *,
    seed: int = SAMPLING_SEED,
) -> np.ndarray:
    """Strategy C: guarantee one row per benign FE-v2 vector, inverse-frequency fill."""
    if budget <= 0:
        raise ValueError("benign budget must be positive")

    benign_df = benign_df.copy()
    benign_df["_vec"] = _fe_vector_key(benign_df)
    benign_df = benign_df.sort_values("url", kind="mergesort")

    groups = benign_df.groupby("_vec", sort=False)
    rep_idx = [g.index[0] for _, g in groups]
    rep_idx_arr = np.array(rep_idx, dtype=int)

    if len(rep_idx_arr) >= budget:
        rng = np.random.default_rng(seed)
        return rng.choice(rep_idx_arr, size=budget, replace=False)

    selected: list[int] = rep_idx.copy()
    remaining = budget - len(selected)
    if remaining <= 0:
        return np.array(selected[:budget], dtype=int)

    pool_idx: list[int] = []
    inv_weights: list[float] = []
    for _, g in groups:
        size = len(g)
        if size <= 1:
            continue
        w = 1.0 / float(size)
        for idx in g.index[1:]:
            pool_idx.append(int(idx))
            inv_weights.append(w)

    if not pool_idx:
        return np.array(selected[:budget], dtype=int)

    weights = np.asarray(inv_weights, dtype=float)
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    if remaining >= len(pool_idx):
        selected.extend(pool_idx)
    else:
        chosen = rng.choice(pool_idx, size=remaining, replace=False, p=weights)
        selected.extend(int(i) for i in chosen)

    return np.array(selected[:budget], dtype=int)


def audit_corpus(frame: pd.DataFrame) -> dict[str, Any]:
    frame = frame.copy()
    frame["_vec"] = _fe_vector_key(frame)
    benign = frame[frame[TARGET_COLUMN] == 0]
    phishing = frame[frame[TARGET_COLUMN] == 1]
    n = len(frame)
    b_vecs = benign["_vec"].nunique()
    p_vecs = phishing["_vec"].nunique()
    all_vecs = frame["_vec"].nunique()
    return {
        "total_rows": int(n),
        "benign_rows": int(len(benign)),
        "phishing_rows": int(len(phishing)),
        "benign_pct": float(len(benign) / n) if n else 0.0,
        "phishing_pct": float(len(phishing) / n) if n else 0.0,
        "benign_phishing_ratio": float(len(benign) / len(phishing)) if len(phishing) else None,
        "unique_fe_vectors": int(all_vecs),
        "benign_unique_vectors": int(b_vecs),
        "phishing_unique_vectors": int(p_vecs),
        "feature_vector_redundancy_pct": float((1 - all_vecs / n) * 100) if n else 0.0,
    }


def build_reduced_baseline(
    *,
    train_csv: Path = TRAIN_CSV_PATH,
    spec: ReducedBaselineSpec = ReducedBaselineSpec(),
    output_dir: Path = DATA_DIR,
    force: bool = False,
) -> dict[str, Any]:
    """Construct and freeze O_reduced per pre-registered Experiment H design."""
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / "reduced_baseline.parquet"
    indices_path = output_dir / "reduced_baseline_indices.csv"
    manifest_path = output_dir / "reduced_baseline_manifest.json"

    if manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    train = pd.read_csv(train_csv)
    source_sha = _sha256_file(train_csv)
    full_audit = audit_corpus(train)

    benign_df = train[train[TARGET_COLUMN] == 0]
    phishing_df = train[train[TARGET_COLUMN] == 1]
    if len(phishing_df) != spec.phishing_rows:
        raise ValueError(
            f"Expected {spec.phishing_rows} phishing rows, found {len(phishing_df)}"
        )

    benign_idx = unique_vector_aware_benign_sample(
        benign_df, spec.benign_budget, seed=spec.seed
    )
    reduced = pd.concat([benign_df.loc[benign_idx], phishing_df], ignore_index=False)
    reduced = reduced.sort_index()
    for col in MODEL_FEATURE_COLUMNS:
        reduced[col] = pd.to_numeric(reduced[col], errors="raise")
    reduced[TARGET_COLUMN] = reduced[TARGET_COLUMN].astype(int)

    if len(reduced) != spec.total_rows:
        raise ValueError(f"Reduced baseline row count {len(reduced)} != {spec.total_rows}")

    reduced_audit = audit_corpus(reduced)
    benign_full_vecs = _fe_vector_key(benign_df).nunique()
    benign_reduced_vecs = _fe_vector_key(reduced[reduced[TARGET_COLUMN] == 0]).nunique()
    benign_cov = benign_reduced_vecs / benign_full_vecs if benign_full_vecs else 0.0
    all_full_vecs = _fe_vector_key(train).nunique()
    all_reduced_vecs = _fe_vector_key(reduced).nunique()
    total_cov = all_reduced_vecs / all_full_vecs if all_full_vecs else 0.0

    if benign_cov < 1.0:
        raise ValueError(f"Benign vector coverage {benign_cov:.4f} < 100%")

    reduced.to_parquet(parquet_path, index=False)
    idx_frame = pd.DataFrame(
        {
            "original_index": reduced.index.astype(int),
            "url": reduced["url"].astype(str),
            "label": reduced[TARGET_COLUMN].astype(int),
            "source": reduced["source"].astype(str),
        }
    )
    idx_frame.to_csv(indices_path, index=False)

    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "reduced_baseline_freeze",
        "source_dataset": str(train_csv),
        "source_sha256": source_sha,
        "sampling_strategy": spec.sampling_strategy,
        "seed": spec.seed,
        "total_rows": spec.total_rows,
        "benign_rows": spec.benign_budget,
        "phishing_rows": spec.phishing_rows,
        "benign_phishing_ratio": reduced_audit["benign_phishing_ratio"],
        "phishing_prevalence": reduced_audit["phishing_pct"],
        "benign_vector_coverage": float(benign_cov),
        "total_vector_coverage": float(total_cov),
        "full_corpus_audit": full_audit,
        "reduced_corpus_audit": reduced_audit,
        "parquet_path": str(parquet_path),
        "parquet_sha256": _sha256_file(parquet_path),
        "indices_path": str(indices_path),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_reduced_baseline(output_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest_path = output_dir / "reduced_baseline_manifest.json"
    parquet_path = output_dir / "reduced_baseline.parquet"
    if not manifest_path.exists() or not parquet_path.exists():
        raise FileNotFoundError("Reduced baseline not built; run build_reduced_baseline first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frame = pd.read_parquet(parquet_path)
    for col in MODEL_FEATURE_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)
    return frame, manifest
