"""Bounded adaptive replay memory (Experiment G — Stratified Chronological Reservoir).

Builds ``(R_t, M_t)`` from eligible adaptive history:

    T_t^G = O ∪ R_t ∪ M_t

where ``R_t`` is the recent window (last W rows) and ``M_t`` is a stratified
reservoir sample from older eligible rows ``A_old,t = A_elig(t) \\ R_t``.
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
import pandas as pd

from src.ml.adaptive.rwr import select_recent_adaptive_window
from src.ml.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN


class ReplayMemoryAudit(TypedDict, total=False):
    """Audit fields for replay-memory construction at train-end time ``t``."""

    replay_enabled: bool
    replay_memory_size: int
    replay_seed: int
    train_end_global_index: int
    eligible_adaptive_count: int
    recent_window_count: int
    old_pool_count: int
    replay_memory_count: int
    oldest_replay_index: int
    newest_replay_index: int
    replay_phishing_count: int
    replay_legitimate_count: int
    replay_phishing_prevalence: float | None
    rwr_window_size: int
    rwr_used_count: int
    window_start_index: int
    window_end_index: int


def _deterministic_reservoir_seed(base_seed: int, train_end: int, class_label: int) -> int:
    """Stable per-(t, class) RNG seed (process-independent)."""
    mixed = int(base_seed) ^ (int(train_end) * 0x9E3779B9) ^ (int(class_label) * 0x85EBCA6B)
    return mixed & 0xFFFFFFFF


def _allocate_class_capacities(
    class_counts: dict[int, int],
    memory_size: int,
) -> dict[int, int]:
    """Allocate replay slots per class with stratified floor + remainder."""
    present = {c: n for c, n in class_counts.items() if n > 0}
    if not present:
        return {}
    total = sum(present.values())
    if total == 0:
        return {}

    cap = min(int(memory_size), total)
    alloc: dict[int, int] = {}
    remainder: list[tuple[float, int]] = []
    assigned = 0
    for cls, count in sorted(present.items()):
        raw = cap * count / total
        base = int(np.floor(raw))
        alloc[cls] = base
        assigned += base
        remainder.append((raw - base, cls))

    leftover = cap - assigned
    for _, cls in sorted(remainder, reverse=True):
        if leftover <= 0:
            break
        alloc[cls] += 1
        leftover -= 1

    if cap >= 2 and len(present) >= 2:
        for cls in present:
            if alloc.get(cls, 0) == 0:
                donor = max(alloc, key=lambda c: alloc[c])
                if alloc[donor] > 1:
                    alloc[donor] -= 1
                    alloc[cls] = 1

    return {c: min(alloc.get(c, 0), present[c]) for c in present}


def deterministic_reservoir_sample(
    rows: list[int],
    capacity: int,
    *,
    seed: int,
) -> list[int]:
    """Deterministic reservoir sampling over row indices (chronological order)."""
    if capacity <= 0 or not rows:
        return []
    if capacity >= len(rows):
        return rows[:]
    rng = np.random.default_rng(int(seed))
    reservoir = rows[:capacity]
    for i in range(capacity, len(rows)):
        j = int(rng.integers(0, i + 1))
        if j < capacity:
            reservoir[j] = rows[i]
    return reservoir


def select_stratified_replay_memory(
    old_pool_df: pd.DataFrame,
    memory_size: int,
    *,
    train_end_global_index: int,
    seed: int = 42,
    label_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sample ``M_t`` from ``A_old,t`` using stratified chronological reservoir."""
    n_old = len(old_pool_df)
    audit: dict[str, Any] = {
        "replay_enabled": True,
        "replay_memory_size": int(memory_size),
        "replay_seed": int(seed),
        "train_end_global_index": int(train_end_global_index),
        "old_pool_count": n_old,
        "replay_memory_count": 0,
        "oldest_replay_index": -1,
        "newest_replay_index": -1,
        "replay_phishing_count": 0,
        "replay_legitimate_count": 0,
        "replay_phishing_prevalence": None,
    }
    if n_old == 0 or memory_size <= 0:
        return old_pool_df.iloc[0:0].copy(), audit

    labels = old_pool_df[label_col].astype(int)
    class_counts = {int(c): int((labels == c).sum()) for c in sorted(labels.unique())}
    capacities = _allocate_class_capacities(class_counts, memory_size)

    selected_positions: list[int] = []
    for cls in sorted(capacities):
        cls_positions = old_pool_df.index[labels == cls].tolist()
        cap = min(capacities[cls], len(cls_positions))
        cls_seed = _deterministic_reservoir_seed(seed, train_end_global_index, cls)
        picked = deterministic_reservoir_sample(cls_positions, cap, seed=cls_seed)
        selected_positions.extend(picked)

    replay = old_pool_df.loc[sorted(selected_positions)].reset_index(drop=True)
    audit["replay_memory_count"] = len(replay)
    if not replay.empty:
        audit["oldest_replay_index"] = int(replay.index.min())
        audit["newest_replay_index"] = int(replay.index.max())
        phish = int((replay[label_col].astype(int) == 1).sum())
        legit = int((replay[label_col].astype(int) == 0).sum())
        audit["replay_phishing_count"] = phish
        audit["replay_legitimate_count"] = legit
        audit["replay_phishing_prevalence"] = float(phish / len(replay))
    return replay, audit


def build_rwr_and_replay_frames(
    eligible_frame: pd.DataFrame,
    *,
    rwr_window_size: int,
    replay_memory_size: int,
    train_end_global_index: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, ReplayMemoryAudit]:
    """Split eligible adaptive history into ``R_t`` and ``M_t``.

    Returns:
        ``(recent_frame, replay_frame, audit)`` where ``recent_frame`` is ``R_t``,
        ``replay_frame`` is ``M_t ⊆ A_old,t``, and audit merges RWR + replay fields.
    """
    recent, rwr_audit = select_recent_adaptive_window(eligible_frame, rwr_window_size)
    n_eligible = len(eligible_frame)
    n_recent = len(recent)
    if n_recent >= n_eligible:
        old_pool = eligible_frame.iloc[0:0].copy()
    else:
        old_pool = eligible_frame.iloc[: n_eligible - n_recent].copy()

    replay, replay_audit = select_stratified_replay_memory(
        old_pool,
        replay_memory_size,
        train_end_global_index=train_end_global_index,
        seed=seed,
    )

    recent_ids = set(recent["prediction_id"].astype(str))
    replay_ids = set(replay["prediction_id"].astype(str))
    overlap = recent_ids & replay_ids
    if overlap:
        raise RuntimeError(f"Replay/recent overlap detected: {len(overlap)} prediction_ids")

    audit: ReplayMemoryAudit = {
        "replay_enabled": True,
        "replay_memory_size": int(replay_memory_size),
        "replay_seed": int(seed),
        "train_end_global_index": int(train_end_global_index),
        "eligible_adaptive_count": n_eligible,
        "recent_window_count": n_recent,
        "old_pool_count": len(old_pool),
        **dict(rwr_audit),
        **replay_audit,
    }
    return recent, replay, audit


def fe_vector_tuples(frame: pd.DataFrame) -> set[tuple]:
    """Unique FE-v2 tuple set for a feature frame."""
    if frame.empty:
        return set()
    return {tuple(row) for row in frame.loc[:, list(MODEL_FEATURE_COLUMNS)].itertuples(index=False, name=None)}


def classify_holdout_memory_category(
    holdout_fe: tuple,
    *,
    v_recent: set[tuple],
    v_replay: set[tuple],
    v_old: set[tuple],
) -> str:
    """Assign exactly one C1–C4 category for a holdout FE vector."""
    if holdout_fe in v_recent:
        return "C1_recent_seen"
    if holdout_fe in v_replay:
        return "C2_replay_only"
    if holdout_fe in v_old:
        return "C3_old_not_replayed"
    return "C4_never_seen_adaptively"


__all__ = [
    "ReplayMemoryAudit",
    "build_rwr_and_replay_frames",
    "classify_holdout_memory_category",
    "deterministic_reservoir_sample",
    "fe_vector_tuples",
    "select_stratified_replay_memory",
]
