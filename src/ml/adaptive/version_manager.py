"""Adaptive model version registry, promotion, and baseline persistence.

``VersionManager`` is the source of truth for the currently deployed model,
its metadata, and the baseline feature distribution used by PSI. It does not
train or compare models.

Authoritative artefact
----------------------
``current_model.joblib`` is the sole authoritative deployed estimator.
``champion.joblib`` is maintained as a byte-identical mirror after every
successful promotion so serving paths cannot diverge.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence, TypedDict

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
    MODEL_VERSION_PREFIX,
    PERFORMANCE_DROP_THRESHOLD,
    PSI_THRESHOLD,
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
    WINDOW_SIZE,
)

logger = logging.getLogger(__name__)

_CURRENT_MODEL_NAME = AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT
_CHAMPION_MIRROR_NAME = DEPLOYED_MODEL_MIRROR_ARTEFACT
_CURRENT_METADATA_NAME = "metadata.json"
_CURRENT_BASELINE_NAME = "baseline_distribution.csv"
_STAGING_DIR_NAME = ".staging"


class DeploymentMetadata(TypedDict):
    """Metadata persisted for a deployed adaptive model version."""

    version: str
    previous_version: str | None
    deployment_time: str
    metrics: dict[str, Any]
    feature_columns: list[str]
    training_size: int
    adaptive_sample_count: int
    base_training_sample_count: int
    window_size: int
    psi_threshold: float
    ks_alpha: float
    performance_drop_threshold: float
    promotion_reason: dict[str, Any] | None
    baseline_distribution_path: str
    model_path: str
    model_family: str
    feature_engineering_contract: str
    feature_matrix_version: str
    authoritative_model_artefact: str


class VersionManager:
    """Persist promoted models, metadata, and PSI baseline distributions.

    Layout::

        models/deployed/
            current_model.joblib   # authoritative estimator
            champion.joblib       # identical mirror of current_model.joblib
            metadata.json
            baseline_distribution.csv
            baseline_v1.0.csv

        models/archive/
            model_v1.0.joblib
            metadata_v1.0.json
            baseline_v1.0.csv
    """

    def __init__(
        self,
        *,
        deployed_dir: Path | None = None,
        archive_dir: Path | None = None,
        version_prefix: str = MODEL_VERSION_PREFIX,
        initial_version: str = INITIAL_MODEL_VERSION,
    ) -> None:
        """Initialise version storage directories.

        Args:
            deployed_dir: Directory for the live model artefacts.
            archive_dir: Directory for archived previous versions.
            version_prefix: Prefix used by version strings (default ``v``).
            initial_version: First version assigned when no model is deployed.
        """
        self.deployed_dir = Path(deployed_dir or DEPLOYED_MODEL_DIR)
        self.archive_dir = Path(archive_dir or ARCHIVE_MODEL_DIR)
        self.version_prefix = version_prefix
        self.initial_version = initial_version
        self.deployed_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)

    @property
    def current_model_path(self) -> Path:
        """Path to the authoritative deployed model artefact."""
        return self.deployed_dir / _CURRENT_MODEL_NAME

    @property
    def champion_mirror_path(self) -> Path:
        """Path to the deployed mirror kept identical to ``current_model_path``."""
        return self.deployed_dir / _CHAMPION_MIRROR_NAME

    @property
    def current_metadata_path(self) -> Path:
        """Path to the currently deployed metadata JSON file."""
        return self.deployed_dir / _CURRENT_METADATA_NAME

    @property
    def current_baseline_path(self) -> Path:
        """Path to the currently deployed PSI baseline CSV."""
        return self.deployed_dir / _CURRENT_BASELINE_NAME

    def versioned_baseline_path(self, version: str) -> Path:
        """Return the deployed versioned baseline path for ``version``."""
        return self.deployed_dir / f"baseline_{version}.csv"

    def promote_candidate(
        self,
        candidate_model: Any,
        candidate_metrics: Mapping[str, Any],
        training_df: pd.DataFrame,
        feature_columns: Sequence[str],
        *,
        adaptive_sample_count: int | None = None,
        base_training_sample_count: int | None = None,
        promotion_reason: Mapping[str, Any] | None = None,
        model_family: str = ADAPTIVE_MODEL_FAMILY,
    ) -> DeploymentMetadata:
        """Promote a candidate model to the deployed slot atomically.

        New artefacts are written to a staging area first. The previous
        deployment is archived only after staging succeeds. Current deployment
        files are replaced only after archive (if any) completes. On failure
        before replacement, the live deployment is left unchanged.

        Args:
            candidate_model: Fitted estimator to deploy.
            candidate_metrics: Evaluation metrics recorded with the version.
            training_df: Training frame used to fit the candidate. Feature
                columns from this frame become the new PSI baseline.
            feature_columns: Ordered feature names required by the model.
            adaptive_sample_count: Optional count of adaptive rows in
                ``training_df``. Defaults to ``0`` when omitted.
            base_training_sample_count: Optional count of original training
                rows. Defaults to ``training_size - adaptive_sample_count``.
            promotion_reason: Optional drift / comparison summary provided by
                the caller. Stored as-is without recalculation.
            model_family: Declared estimator family (default XGBoost).

        Returns:
            Deployment metadata written to ``metadata.json``.

        Raises:
            ValueError: If ``feature_columns`` is empty or missing from
                ``training_df``.
        """
        features = [str(column) for column in feature_columns]
        if not features:
            raise ValueError("feature_columns must contain at least one feature.")
        missing = [column for column in features if column not in training_df.columns]
        if missing:
            raise ValueError(
                f"training_df is missing required feature columns: {missing}."
            )

        previous = self._read_metadata_if_present()
        previous_version = None if previous is None else str(previous["version"])
        version = self._next_version(previous_version)

        training_size = int(len(training_df))
        adaptive_count = (
            0 if adaptive_sample_count is None else int(adaptive_sample_count)
        )
        if adaptive_count < 0:
            raise ValueError("adaptive_sample_count must be non-negative.")
        if base_training_sample_count is None:
            base_count = max(training_size - adaptive_count, 0)
        else:
            base_count = int(base_training_sample_count)
            if base_count < 0:
                raise ValueError("base_training_sample_count must be non-negative.")

        metadata: DeploymentMetadata = {
            "version": version,
            "previous_version": previous_version,
            "deployment_time": datetime.now(timezone.utc).isoformat(),
            "metrics": dict(candidate_metrics),
            "feature_columns": features,
            "training_size": training_size,
            "adaptive_sample_count": adaptive_count,
            "base_training_sample_count": base_count,
            "window_size": int(WINDOW_SIZE),
            "psi_threshold": float(PSI_THRESHOLD),
            "ks_alpha": float(KS_ALPHA),
            "performance_drop_threshold": float(PERFORMANCE_DROP_THRESHOLD),
            "promotion_reason": (
                None if promotion_reason is None else dict(promotion_reason)
            ),
            "baseline_distribution_path": str(self.current_baseline_path),
            "model_path": str(self.current_model_path),
            "model_family": str(model_family),
            "feature_engineering_contract": REQUIRED_FEATURE_ENGINEERING_CONTRACT,
            "feature_matrix_version": REQUIRED_FEATURE_MATRIX_VERSION,
            "authoritative_model_artefact": _CURRENT_MODEL_NAME,
        }

        baseline = training_df.loc[:, features].copy()
        staging_dir = self.deployed_dir / _STAGING_DIR_NAME
        self._reset_directory(staging_dir)

        staged_model = staging_dir / _CURRENT_MODEL_NAME
        staged_mirror = staging_dir / _CHAMPION_MIRROR_NAME
        staged_metadata = staging_dir / _CURRENT_METADATA_NAME
        staged_baseline = staging_dir / _CURRENT_BASELINE_NAME
        staged_versioned_baseline = staging_dir / f"baseline_{version}.csv"

        try:
            # 1–3. Persist candidate artefacts to staging only.
            # Authority and mirror are written from the same dump so they match.
            joblib.dump(candidate_model, staged_model)
            shutil.copy2(staged_model, staged_mirror)
            self._write_metadata(staged_metadata, metadata)
            baseline.to_csv(staged_baseline, index=False)
            baseline.to_csv(staged_versioned_baseline, index=False)

            # 4. Archive previous deployment while current files are intact.
            if previous is not None:
                self._archive_current(previous)

            # 5. Replace current deployment from successful staging outputs.
            # Metadata is replaced last so it acts as the commit marker.
            self._atomic_replace(staged_model, self.current_model_path)
            self._atomic_replace(staged_mirror, self.champion_mirror_path)
            self._atomic_replace(staged_baseline, self.current_baseline_path)
            self._atomic_replace(
                staged_versioned_baseline,
                self.versioned_baseline_path(version),
            )
            self._atomic_replace(staged_metadata, self.current_metadata_path)
        except Exception:
            logger.exception(
                "Promotion failed before current deployment was fully replaced; "
                "live deployment left unchanged where possible."
            )
            raise
        finally:
            self._reset_directory(staging_dir, recreate=False)

        logger.info(
            "Promoted candidate to deployed version=%s | family=%s | training_size=%d",
            version,
            metadata["model_family"],
            metadata["training_size"],
        )
        return metadata

    def get_current_model(self) -> Any:
        """Load the authoritative currently deployed model.

        Always reads ``current_model.joblib``. Callers must not load
        ``champion.joblib`` separately for adaptive scoring.

        Returns:
            Deserialised estimator.

        Raises:
            FileNotFoundError: If no deployed model exists.
        """
        if not self.current_model_path.exists():
            raise FileNotFoundError(
                f"No deployed model found at {self.current_model_path}."
            )
        return joblib.load(self.current_model_path)

    def get_current_metadata(self) -> DeploymentMetadata:
        """Load metadata for the currently deployed model.

        Returns:
            Deployment metadata mapping.

        Raises:
            FileNotFoundError: If metadata has not been written yet.
        """
        metadata = self._read_metadata_if_present()
        if metadata is None:
            raise FileNotFoundError(
                f"No deployed metadata found at {self.current_metadata_path}."
            )
        return metadata

    def get_current_baseline(self) -> pd.DataFrame:
        """Load the baseline feature distribution for PSI comparisons.

        Returns:
            DataFrame of baseline feature values.

        Raises:
            FileNotFoundError: If the baseline artefact is missing.
        """
        if not self.current_baseline_path.exists():
            raise FileNotFoundError(
                f"No baseline distribution found at {self.current_baseline_path}."
            )
        return pd.read_csv(self.current_baseline_path)

    def _next_version(self, current_version: str | None) -> str:
        """Return the next ``vMAJOR.MINOR`` version string."""
        if current_version is None:
            return self.initial_version

        body = current_version
        if body.startswith(self.version_prefix):
            body = body[len(self.version_prefix) :]

        try:
            major_str, minor_str = body.split(".", maxsplit=1)
            major = int(major_str)
            minor = int(minor_str)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported version format {current_version!r}; "
                f"expected '{self.version_prefix}<major>.<minor>'."
            ) from exc
        return f"{self.version_prefix}{major}.{minor + 1}"

    def _archive_current(self, metadata: DeploymentMetadata) -> None:
        """Copy current deployed artefacts into the archive directory."""
        version = metadata["version"]
        archive_model = self.archive_dir / f"model_{version}.joblib"
        archive_metadata = self.archive_dir / f"metadata_{version}.json"
        archive_baseline = self.archive_dir / f"baseline_{version}.csv"

        if self.current_model_path.exists():
            shutil.copy2(self.current_model_path, archive_model)
        if self.current_metadata_path.exists():
            shutil.copy2(self.current_metadata_path, archive_metadata)

        versioned_baseline = self.versioned_baseline_path(version)
        if versioned_baseline.exists():
            shutil.copy2(versioned_baseline, archive_baseline)
        elif self.current_baseline_path.exists():
            shutil.copy2(self.current_baseline_path, archive_baseline)

        logger.info("Archived deployed version=%s → %s", version, self.archive_dir)

    def _read_metadata_if_present(self) -> DeploymentMetadata | None:
        """Return current metadata when present, else ``None``."""
        if not self.current_metadata_path.exists():
            return None
        with self.current_metadata_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return self._normalise_metadata(payload)

    @staticmethod
    def _normalise_metadata(payload: Mapping[str, Any]) -> DeploymentMetadata:
        """Coerce persisted JSON into ``DeploymentMetadata`` with defaults."""
        training_size = int(payload["training_size"])
        adaptive_count = int(payload.get("adaptive_sample_count", 0))
        base_count = payload.get("base_training_sample_count")
        if base_count is None:
            base_count = max(training_size - adaptive_count, 0)

        promotion_reason = payload.get("promotion_reason")
        return {
            "version": str(payload["version"]),
            "previous_version": payload.get("previous_version"),
            "deployment_time": str(payload["deployment_time"]),
            "metrics": dict(payload.get("metrics", {})),
            "feature_columns": list(payload.get("feature_columns", [])),
            "training_size": training_size,
            "adaptive_sample_count": adaptive_count,
            "base_training_sample_count": int(base_count),
            "window_size": int(payload.get("window_size", WINDOW_SIZE)),
            "psi_threshold": float(payload.get("psi_threshold", PSI_THRESHOLD)),
            "ks_alpha": float(payload.get("ks_alpha", KS_ALPHA)),
            "performance_drop_threshold": float(
                payload.get("performance_drop_threshold", PERFORMANCE_DROP_THRESHOLD)
            ),
            "promotion_reason": (
                None if promotion_reason is None else dict(promotion_reason)
            ),
            "baseline_distribution_path": str(payload["baseline_distribution_path"]),
            "model_path": str(payload["model_path"]),
            "model_family": str(payload.get("model_family", ADAPTIVE_MODEL_FAMILY)),
            "feature_engineering_contract": str(
                payload.get(
                    "feature_engineering_contract",
                    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
                )
            ),
            "feature_matrix_version": str(
                payload.get("feature_matrix_version", REQUIRED_FEATURE_MATRIX_VERSION)
            ),
            "authoritative_model_artefact": str(
                payload.get(
                    "authoritative_model_artefact",
                    AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
                )
            ),
        }

    @staticmethod
    def _write_metadata(path: Path, metadata: DeploymentMetadata) -> None:
        """Write metadata JSON for research reproducibility."""
        with path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)

    @staticmethod
    def _atomic_replace(source: Path, destination: Path) -> None:
        """Replace ``destination`` with ``source`` via a temporary file."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)

    @staticmethod
    def _reset_directory(path: Path, *, recreate: bool = True) -> None:
        """Remove ``path`` if present and optionally recreate it empty."""
        if path.exists():
            shutil.rmtree(path)
        if recreate:
            path.mkdir(parents=True, exist_ok=True)


__all__ = ["DeploymentMetadata", "VersionManager"]
