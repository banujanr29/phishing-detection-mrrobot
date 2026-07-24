"""Recent-Window Retraining (RWR) helpers for Experiment D.

Storage retains the full cumulative adaptive history. Candidate training
uses only the most recent ``window_size`` verified samples (insertion order).
"""

from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd


class RWRWindowAudit(TypedDict):
    """Audit fields describing the adaptive slice used for candidate training."""

    rwr_enabled: bool
    rwr_window_size: int | None
    adaptive_total_count: int
    rwr_used_count: int
    window_start_index: int
    window_end_index: int
    oldest_sample_index: int
    newest_sample_index: int


def select_recent_adaptive_window(
    adaptive_df: pd.DataFrame,
    window_size: int | None,
) -> tuple[pd.DataFrame, RWRWindowAudit]:
    """Return the adaptive tail used for candidate training.

    Args:
        adaptive_df: Full adaptive frame in insertion order (may be empty).
        window_size: Maximum adaptive rows for training. ``None`` disables
            windowing and returns the full frame.

    Returns:
        ``(training_frame, audit)`` where ``training_frame`` is a shallow
        row subset (chronological order preserved) and ``audit`` describes
        the slice relative to the full history.
    """
    total = int(len(adaptive_df))
    if window_size is None or total == 0:
        audit: RWRWindowAudit = {
            "rwr_enabled": window_size is not None,
            "rwr_window_size": window_size,
            "adaptive_total_count": total,
            "rwr_used_count": total,
            "window_start_index": 0 if total else -1,
            "window_end_index": total - 1 if total else -1,
            "oldest_sample_index": 0 if total else -1,
            "newest_sample_index": total - 1 if total else -1,
        }
        return adaptive_df.copy(), audit

    if window_size <= 0:
        raise ValueError(f"window_size must be positive; received {window_size!r}.")

    used = min(int(window_size), total)
    start = total - used
    end = total - 1
    windowed = adaptive_df.iloc[start:total].reset_index(drop=True)
    audit = {
        "rwr_enabled": True,
        "rwr_window_size": int(window_size),
        "adaptive_total_count": total,
        "rwr_used_count": used,
        "window_start_index": start,
        "window_end_index": end,
        "oldest_sample_index": start,
        "newest_sample_index": end,
    }
    return windowed, audit


def tier_counts_in_index_range(
    start: int,
    end_inclusive: int,
    tier_boundaries: list[tuple[str, int, int]],
) -> dict[str, int]:
    """Count samples per tier for global adaptive indices ``[start, end]``.

    ``tier_boundaries`` entries are ``(tier_name, lo, hi)`` with half-open
    global index ranges ``[lo, hi)``.
    """
    if end_inclusive < start:
        return {name: 0 for name, _, _ in tier_boundaries}

    counts: dict[str, int] = {}
    end_exclusive = end_inclusive + 1
    for name, lo, hi in tier_boundaries:
        overlap = max(0, min(end_exclusive, hi) - max(start, lo))
        counts[name] = int(overlap)
    return counts


def prevalence_positive(frame: pd.DataFrame, label_col: str) -> float | None:
    """Return positive-class rate or ``None`` when empty."""
    if frame.empty or label_col not in frame.columns:
        return None
    labels = frame[label_col]
    if "verified_label" in frame.columns and label_col not in labels:
        labels = frame["verified_label"]
    y = labels.astype(int)
    return float(y.mean())


def rwr_audit_as_dict(audit: RWRWindowAudit) -> dict[str, Any]:
    """Return a JSON-serialisable copy of ``audit``."""
    return dict(audit)


__all__ = [
    "RWRWindowAudit",
    "prevalence_positive",
    "rwr_audit_as_dict",
    "select_recent_adaptive_window",
    "tier_counts_in_index_range",
]
