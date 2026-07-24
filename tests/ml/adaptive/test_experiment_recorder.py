"""Unit tests for adaptive experiment artefact recorder."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.ml.adaptive.experiment_recorder import AdaptiveExperimentRecorder


class ExperimentRecorderTests(unittest.TestCase):
    """JSON artefact persistence for Notebook 09 reproducibility."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.recorder = AdaptiveExperimentRecorder(Path(self._tmpdir.name))

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_record_cycle_and_drift(self) -> None:
        cycle_path = self.recorder.record_cycle({"drift_detected": False})
        drift_path = self.recorder.record_drift({"psi_trigger": True})
        promo_path = self.recorder.record_promotion({"version": "v1.1"})
        stats_path = self.recorder.record_verified_stats({"adaptive_dataset_size": 3})

        for path in (cycle_path, drift_path, promo_path, stats_path):
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("artefact_type", payload)
            self.assertIn("recorded_at_utc", payload)


if __name__ == "__main__":
    unittest.main()
