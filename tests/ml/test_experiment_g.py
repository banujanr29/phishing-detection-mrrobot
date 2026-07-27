"""Tests for Experiment G bounded replay memory protocol."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.ml.adaptive.ddap import DDAPConfig, DDAPRegistry, VerifiedStreamSample
from src.ml.adaptive.replay_memory import (
    build_rwr_and_replay_frames,
    classify_holdout_memory_category,
    select_stratified_replay_memory,
)
from src.ml.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN
from src.ml.experiment_g import DEFAULT_G_PROTOCOL, default_g_ddap_config, run_experiment_g


def _make_adaptive_frame(n: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        feats = {c: float((i + j) % 7) for j, c in enumerate(MODEL_FEATURE_COLUMNS)}
        rows.append(
            {
                **feats,
                TARGET_COLUMN: int(i % 3 == 0),
                "url": f"http://example.com/{i}",
                "prediction_id": f"pid-{i}",
            }
        )
    return pd.DataFrame(rows)


def test_protocol_frozen_parameters():
    assert DEFAULT_G_PROTOCOL.rwr_window_size == 10_000
    assert DEFAULT_G_PROTOCOL.replay_memory_size == 5_000
    assert DEFAULT_G_PROTOCOL.replay_seed == 42
    assert DEFAULT_G_PROTOCOL.xgb_train_from_scratch is True
    assert DEFAULT_G_PROTOCOL.xgb_model_continuation is False


def test_replay_only_from_old_pool():
    frame = _make_adaptive_frame(15_000)
    recent, replay, audit = build_rwr_and_replay_frames(
        frame,
        rwr_window_size=10_000,
        replay_memory_size=5_000,
        train_end_global_index=14_999,
        seed=42,
    )
    recent_ids = set(recent["prediction_id"])
    replay_ids = set(replay["prediction_id"])
    old_ids = set(frame.iloc[:5000]["prediction_id"])
    assert replay_ids.issubset(old_ids)
    assert recent_ids.isdisjoint(replay_ids)
    assert len(replay) <= 5_000


def test_replay_empty_when_no_old_pool():
    frame = _make_adaptive_frame(100)
    _, replay, audit = build_rwr_and_replay_frames(
        frame, rwr_window_size=10_000, replay_memory_size=5_000, train_end_global_index=99, seed=42
    )
    assert replay.empty
    assert audit["replay_memory_count"] == 0


def test_replay_when_old_smaller_than_m():
    frame = _make_adaptive_frame(12_000)
    recent, replay, _ = build_rwr_and_replay_frames(
        frame, rwr_window_size=10_000, replay_memory_size=5_000, train_end_global_index=11_999, seed=42
    )
    assert len(recent) == 10_000
    assert len(replay) == 2_000


def test_replay_deterministic_with_seed_42():
    frame = _make_adaptive_frame(20_000)
    _, replay_a, _ = build_rwr_and_replay_frames(
        frame, rwr_window_size=10_000, replay_memory_size=5_000, train_end_global_index=19_999, seed=42
    )
    _, replay_b, _ = build_rwr_and_replay_frames(
        frame, rwr_window_size=10_000, replay_memory_size=5_000, train_end_global_index=19_999, seed=42
    )
    assert replay_a["prediction_id"].tolist() == replay_b["prediction_id"].tolist()


def test_class_stratification_preserves_both_classes():
    rows = []
    for i in range(6_000):
        rows.append(
            {
                **{c: 1.0 for c in MODEL_FEATURE_COLUMNS},
                TARGET_COLUMN: int(i % 2),
                "url": f"http://x/{i}",
                "prediction_id": f"p{i}",
            }
        )
    old = pd.DataFrame(rows)
    replay, audit = select_stratified_replay_memory(old, 100, train_end_global_index=999, seed=42)
    assert audit["replay_phishing_count"] > 0
    assert audit["replay_legitimate_count"] > 0


def test_holdout_categories_mutually_exclusive():
    v_r = {(1.0, 2.0)}
    v_m = {(3.0, 4.0)}
    v_old = v_r | v_m | {(5.0, 6.0)}
    assert classify_holdout_memory_category((1.0, 2.0), v_recent=v_r, v_replay=v_m, v_old=v_old) == "C1_recent_seen"
    assert classify_holdout_memory_category((3.0, 4.0), v_recent=v_r, v_replay=v_m, v_old=v_old) == "C2_replay_only"
    assert classify_holdout_memory_category((5.0, 6.0), v_recent=v_r, v_replay=v_m, v_old=v_old) == "C3_old_not_replayed"
    assert classify_holdout_memory_category((9.0, 9.0), v_recent=v_r, v_replay=v_m, v_old=v_old) == "C4_never_seen_adaptively"


def test_xgb_model_continuation_disabled_in_protocol():
    assert DEFAULT_G_PROTOCOL.xgb_model_continuation is False
    src = Path(__file__).resolve().parents[2] / "src" / "ml" / "adaptive" / "retraining_engine.py"
    text = src.read_text(encoding="utf-8")
    assert "xgb_model" not in text


def test_leakage_holdout_not_in_replay():
    registry = DDAPRegistry()
    for i in range(600):
        registry.append_verified_sample(
            VerifiedStreamSample(
                prediction_id=f"p{i}",
                global_stream_index=i,
                tier="external",
                row_in_tier=i,
                url=f"u{i}",
                features={c: 0.0 for c in MODEL_FEATURE_COLUMNS},
                verified_label=0,
                prediction=0,
                probability=0.1,
                model_version="v1.0",
            )
        )
    eligible = registry.training_eligible_samples(499)
    frame = registry.samples_to_frame(eligible)
    recent, replay, _ = build_rwr_and_replay_frames(
        frame, rwr_window_size=100, replay_memory_size=50, train_end_global_index=499, seed=42
    )
    holdout_ids = {f"p{i}" for i in range(500, 550)}
    assert set(replay["prediction_id"]).isdisjoint(holdout_ids)
    assert set(recent["prediction_id"]).isdisjoint(holdout_ids)


def test_smoke_run_experiment_g():
    cfg = DDAPConfig(rwr_window_size=100, recent_holdout_size=50, stability_f1_tolerance=0.004945)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        summary = run_experiment_g(report_dir=out, ddap_config=cfg, max_stream_rows=600)
        assert summary["activity"]["n_evaluations"] >= 1
        leakage = pd.read_csv(out / "leakage_audit.csv")
        assert leakage["overlap_count"].max() == 0
        assert (out / "matched_f_vs_g.csv").exists()
