"""Unit tests for FE v2 adaptive feature-contract helpers."""

from __future__ import annotations

import unittest

import pandas as pd

from src.ml.adaptive.feature_contract import (
    FeatureContractError,
    validate_feature_mapping,
    validate_official_fe_v2_inputs,
)
from src.ml.constants import MODEL_FEATURE_COLUMNS


class FeatureContractTests(unittest.TestCase):
    """Schema / contract validation for adaptive inputs."""

    def test_custom_schema_presence_only(self) -> None:
        frame = pd.DataFrame({"feat_a": [1.0], "feat_b": [0.0], "label": [1]})
        provenance = validate_official_fe_v2_inputs(
            feature_columns=["feat_a", "feat_b"],
            frames={"toy": frame},
        )
        self.assertEqual(provenance["schema"], "custom")

    def test_missing_column_raises(self) -> None:
        frame = pd.DataFrame({"feat_a": [1.0]})
        with self.assertRaises(FeatureContractError):
            validate_official_fe_v2_inputs(
                feature_columns=["feat_a", "feat_b"],
                frames={"toy": frame},
            )

    def test_nested_features_accepted(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "features": {"feat_a": 1.0, "feat_b": 0.5},
                    "verified_label": 1,
                }
            ]
        )
        validate_official_fe_v2_inputs(
            feature_columns=["feat_a", "feat_b"],
            frames={"adaptive": frame},
        )

    def test_official_contract_mismatch_raises(self) -> None:
        cols = list(MODEL_FEATURE_COLUMNS)
        frame = pd.DataFrame([{name: 0.0 for name in cols}])
        with self.assertRaises(FeatureContractError):
            validate_official_fe_v2_inputs(
                feature_columns=cols,
                frames={"official": frame},
                feature_engineering_contract="fe_v1_raw",
            )

    def test_feature_mapping_validation(self) -> None:
        with self.assertRaises(FeatureContractError):
            validate_feature_mapping({"feat_a": 1.0}, ["feat_a", "feat_b"])


if __name__ == "__main__":
    unittest.main()
