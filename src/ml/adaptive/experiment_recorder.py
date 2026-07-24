"""Lightweight persistence of adaptive experiment artefacts for Notebook 09.

Writes JSON summaries under ``reports/adaptive/`` without changing the adaptive
learning algorithm or storage architecture. Intended for dissertation
reproducibility of cycle / drift / promotion outcomes.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.ml.adaptive.config import ADAPTIVE_REPORT_DIR

logger = logging.getLogger(__name__)


class AdaptiveExperimentRecorder:
    """Persist adaptive cycle artefacts as timestamped JSON files.

    Layout::

        reports/adaptive/
            cycles/cycle_<utc>.json
            drift/drift_<utc>.json
            promotions/promotion_<version>_<utc>.json
            verified_stats/verified_stats_<utc>.json
    """

    def __init__(self, report_dir: Path | None = None) -> None:
        """Initialise the recorder.

        Args:
            report_dir: Root adaptive report directory. Defaults to
                ``ADAPTIVE_REPORT_DIR``.
        """
        self.report_dir = Path(report_dir or ADAPTIVE_REPORT_DIR)
        self.cycles_dir = self.report_dir / "cycles"
        self.drift_dir = self.report_dir / "drift"
        self.promotions_dir = self.report_dir / "promotions"
        self.verified_stats_dir = self.report_dir / "verified_stats"

    def ensure_directories(self) -> None:
        """Create artefact subdirectories when missing."""
        for path in (
            self.report_dir,
            self.cycles_dir,
            self.drift_dir,
            self.promotions_dir,
            self.verified_stats_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def record_cycle(
        self,
        status: Mapping[str, Any],
        *,
        extras: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write one adaptive-cycle summary JSON and return its path."""
        self.ensure_directories()
        stamp = _utc_stamp()
        payload = {
            "artefact_type": "adaptive_cycle_summary",
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": dict(status),
            "extras": dict(extras or {}),
        }
        path = self.cycles_dir / f"cycle_{stamp}.json"
        _write_json(path, payload)
        logger.info("Wrote adaptive cycle artefact → %s", path)
        return path

    def record_drift(
        self,
        drift_payload: Mapping[str, Any],
        *,
        extras: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write one drift-report JSON and return its path."""
        self.ensure_directories()
        stamp = _utc_stamp()
        payload = {
            "artefact_type": "adaptive_drift_report",
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "drift": dict(drift_payload),
            "extras": dict(extras or {}),
        }
        path = self.drift_dir / f"drift_{stamp}.json"
        _write_json(path, payload)
        logger.info("Wrote adaptive drift artefact → %s", path)
        return path

    def record_promotion(
        self,
        deployment_metadata: Mapping[str, Any],
        *,
        extras: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write promoted-model metadata JSON and return its path."""
        self.ensure_directories()
        stamp = _utc_stamp()
        version = str(deployment_metadata.get("version", "unknown")).replace("/", "_")
        payload = {
            "artefact_type": "adaptive_promotion_metadata",
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "deployment": dict(deployment_metadata),
            "extras": dict(extras or {}),
        }
        path = self.promotions_dir / f"promotion_{version}_{stamp}.json"
        _write_json(path, payload)
        logger.info("Wrote adaptive promotion artefact → %s", path)
        return path

    def record_verified_stats(
        self,
        stats: Mapping[str, Any],
        *,
        extras: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write verified-sample statistics JSON and return its path."""
        self.ensure_directories()
        stamp = _utc_stamp()
        payload = {
            "artefact_type": "adaptive_verified_sample_stats",
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "stats": dict(stats),
            "extras": dict(extras or {}),
        }
        path = self.verified_stats_dir / f"verified_stats_{stamp}.json"
        _write_json(path, payload)
        logger.info("Wrote adaptive verified-stats artefact → %s", path)
        return path


def _utc_stamp() -> str:
    """Return a filesystem-safe UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON with stable formatting for research artefacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)


__all__ = ["AdaptiveExperimentRecorder"]
