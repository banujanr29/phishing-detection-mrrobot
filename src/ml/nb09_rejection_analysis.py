"""Explain why NB09 adaptive candidates were rejected (analysis only).

Does **not** modify the adaptive protocol, drift rule, or promotion rule.
Reads frozen NB09 cycle / verified-stats artefacts and produces dissertation-
ready rejection diagnostics under ``reports/nb09/rejection_analysis/``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ml.constants import PROJECT_ROOT, REPORTS_DIR

logger = logging.getLogger(__name__)

NB09_DIR: Path = REPORTS_DIR / "nb09"
OUT_DIR: Path = NB09_DIR / "rejection_analysis"
TIER_ORDER: tuple[str, ...] = ("easy", "medium", "hard")
NEAR_TIE_F1_EPS: float = 1e-4


@dataclass(frozen=True)
class RejectionAnalysisAssumptions:
    """Documented scope limits for the rejection study."""

    promotion_rule: str = "candidate_f1 > current_f1 (strict)"
    comparison_source: str = "reports/nb09/cycles/cycles_{tier}.csv"
    pr_auc_in_comparison_payload: bool = False
    pr_auc_note: str = (
        "Frozen RetrainingEngine / ModelComparator payloads do not persist "
        "PR-AUC for candidates; PR-AUC deltas are therefore unavailable "
        "without re-training (which this analysis deliberately does not do)."
    )


def _as_bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1"}


def _as_bool(series: pd.Series) -> pd.Series:
    return series.map(_as_bool_value)


def _parse_json(value: Any) -> dict[str, Any] | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, dict):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    parsed = json.loads(text)
    return parsed if isinstance(parsed, dict) else None


def load_retraining_events(
    cycles_dir: Path = NB09_DIR / "cycles",
) -> pd.DataFrame:
    """Load all retraining events from per-tier cycle CSVs."""
    frames: list[pd.DataFrame] = []
    for tier in TIER_ORDER:
        path = cycles_dir / f"cycles_{tier}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, low_memory=False)
        frames.append(frame)
    cycles = pd.concat(frames, ignore_index=True)
    events = cycles[_as_bool(cycles["retraining_triggered"])].copy()
    events = events.reset_index(drop=True)
    events["rejection_event_id"] = np.arange(1, len(events) + 1)
    return events


def load_verified_stats_index(
    verified_dir: Path = NB09_DIR / "adaptive_artefacts" / "verified_stats",
) -> pd.DataFrame:
    """Index verified-sample class counts by adaptive_dataset_size."""
    rows: list[dict[str, Any]] = []
    if not verified_dir.exists():
        return pd.DataFrame()
    for path in sorted(verified_dir.glob("verified_stats_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        stats = payload.get("stats") or {}
        size = stats.get("adaptive_dataset_size")
        if size is None:
            continue
        pos = int(stats.get("verified_label_positive_count", 0))
        neg = int(stats.get("verified_label_negative_count", 0))
        total = pos + neg
        rows.append(
            {
                "adaptive_dataset_size": int(size),
                "verified_positive": pos,
                "verified_negative": neg,
                "verified_total": total,
                "phishing_prevalence": (pos / total) if total else None,
                "verified_stats_path": str(path.relative_to(PROJECT_ROOT)).replace(
                    "\\", "/"
                ),
                "recorded_at_utc": payload.get("recorded_at_utc"),
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    # Prefer the latest recording for each size (smoke + full runs may coexist).
    frame = frame.sort_values("recorded_at_utc").drop_duplicates(
        "adaptive_dataset_size", keep="last"
    )
    return frame.reset_index(drop=True)


def classify_rejection_reason(row: Mapping[str, Any]) -> dict[str, Any]:
    """Identify formal and dominant secondary reasons for a rejection."""
    delta_f1 = float(row["delta_f1"])
    delta_precision = float(row["delta_precision"])
    delta_recall = float(row["delta_recall"])
    delta_roc = (
        None if row.get("delta_roc_auc") is None else float(row["delta_roc_auc"])
    )

    formal = "candidate_f1_not_strictly_greater_than_current_f1"
    if abs(delta_f1) <= NEAR_TIE_F1_EPS:
        band = "near_tie_below_threshold"
    else:
        band = "clear_f1_deficit"

    secondary_worse = []
    if delta_precision < 0:
        secondary_worse.append("precision")
    if delta_recall < 0:
        secondary_worse.append("recall")
    if delta_roc is not None and delta_roc < 0:
        secondary_worse.append("roc_auc")

    if delta_recall > 0 and delta_precision < 0:
        dominant = "f1_lost_despite_recall_gain_precision_drop_dominates"
    elif delta_precision > 0 and delta_recall < 0:
        dominant = "f1_lost_despite_precision_gain_recall_drop_dominates"
    elif delta_precision < 0 and delta_recall < 0:
        if abs(delta_precision) >= abs(delta_recall):
            dominant = "f1_lost_both_sides_precision_larger_deficit"
        else:
            dominant = "f1_lost_both_sides_recall_larger_deficit"
    elif delta_precision == 0 and delta_recall < 0:
        dominant = "f1_lost_recall_only"
    elif delta_recall == 0 and delta_precision < 0:
        dominant = "f1_lost_precision_only"
    else:
        dominant = "f1_lost_mixed_secondary_pattern"

    if band == "near_tie_below_threshold":
        dominant = "near_tie_failed_strict_greater_than_rule"

    return {
        "formal_rejection_reason": formal,
        "rejection_margin_band": band,
        "dominant_failure_mode": dominant,
        "secondary_metrics_worse": secondary_worse,
        "all_reported_secondary_worse": set(secondary_worse)
        >= {"precision", "recall", "roc_auc"},
    }


def build_rejection_table(events: pd.DataFrame, verified: pd.DataFrame) -> pd.DataFrame:
    """Expand each retrain into candidate-vs-deployed deltas + context."""
    rows: list[dict[str, Any]] = []
    verified_by_size = (
        verified.set_index("adaptive_dataset_size")
        if not verified.empty
        else pd.DataFrame()
    )

    for _, event in events.iterrows():
        comp = _parse_json(event.get("comparison_summary_json"))
        if comp is None:
            raise ValueError(
                f"Missing comparison_summary_json for tier={event.get('tier')} "
                f"cycle={event.get('cycle_index')}"
            )
        psi = _parse_json(event.get("psi_summary_json")) or {}
        ks = _parse_json(event.get("ks_summary_json")) or {}
        perf = _parse_json(event.get("performance_summary_json")) or {}

        current_f1 = float(comp["current_f1"])
        candidate_f1 = float(comp["candidate_f1"])
        current_precision = float(comp["current_precision"])
        candidate_precision = float(comp["candidate_precision"])
        current_recall = float(comp["current_recall"])
        candidate_recall = float(comp["candidate_recall"])
        current_roc = comp.get("current_roc_auc")
        candidate_roc = comp.get("candidate_roc_auc")

        size = int(event["adaptive_dataset_size"])
        class_dist: dict[str, Any] = {
            "verified_positive": None,
            "verified_negative": None,
            "verified_total": None,
            "phishing_prevalence": None,
        }
        if not verified_by_size.empty and size in verified_by_size.index:
            hit = verified_by_size.loc[size]
            if isinstance(hit, pd.DataFrame):
                hit = hit.iloc[-1]
            class_dist = {
                "verified_positive": int(hit["verified_positive"]),
                "verified_negative": int(hit["verified_negative"]),
                "verified_total": int(hit["verified_total"]),
                "phishing_prevalence": float(hit["phishing_prevalence"])
                if hit["phishing_prevalence"] is not None
                else None,
            }

        row: dict[str, Any] = {
            "rejection_event_id": int(event["rejection_event_id"]),
            "tier": event["tier"],
            "cycle_index": int(event["cycle_index"]),
            "sample_index": int(event["sample_index"]),
            "row_in_tier": int(event["row_in_tier"]),
            "model_version": event["current_model_version"],
            "candidate_rejected": _as_bool_value(event["candidate_rejected"]),
            "candidate_promoted": _as_bool_value(event["candidate_promoted"]),
            "adaptive_dataset_size": size,
            "retraining_duration_seconds": float(event["processing_time_seconds"]),
            "drift_detected": _as_bool_value(event["drift_detected"]),
            "drift_reason": event.get("drift_reason"),
            "psi_trigger": _as_bool_value(event["psi_trigger"]),
            "ks_trigger": _as_bool_value(event["ks_trigger"]),
            "psi_mean": psi.get("average_psi", psi.get("mean_psi")),
            "psi_max": psi.get("max_psi"),
            "psi_n_drifted_features": len(psi.get("drifted_features") or []),
            "ks_average": ks.get("average_ks"),
            "ks_n_significant_features": len(ks.get("significant_features") or []),
            "window_performance_f1": perf.get("f1_score", event.get("performance_f1")),
            "window_performance_n": perf.get(
                "sample_count", event.get("performance_sample_count")
            ),
            "comparator_reason": comp.get("reason"),
            "current_f1": current_f1,
            "candidate_f1": candidate_f1,
            "delta_f1": candidate_f1 - current_f1,
            "current_precision": current_precision,
            "candidate_precision": candidate_precision,
            "delta_precision": candidate_precision - current_precision,
            "current_recall": current_recall,
            "candidate_recall": candidate_recall,
            "delta_recall": candidate_recall - current_recall,
            "current_roc_auc": None if current_roc is None else float(current_roc),
            "candidate_roc_auc": None if candidate_roc is None else float(candidate_roc),
            "delta_roc_auc": (
                None
                if current_roc is None or candidate_roc is None
                else float(candidate_roc) - float(current_roc)
            ),
            "current_pr_auc": None,
            "candidate_pr_auc": None,
            "delta_pr_auc": None,
            "pr_auc_available": False,
            **class_dist,
        }
        row.update(classify_rejection_reason(row))
        rows.append(row)

    return pd.DataFrame(rows)


def summarise_rejections(table: pd.DataFrame) -> dict[str, Any]:
    """Aggregate rejection margins and failure-mode frequencies."""
    n = len(table)
    delta_f1 = table["delta_f1"].astype(float)
    delta_precision = table["delta_precision"].astype(float)
    delta_recall = table["delta_recall"].astype(float)
    delta_roc = table["delta_roc_auc"].astype(float)

    def _metric_block(series: pd.Series) -> dict[str, Any]:
        return {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "p05": float(series.quantile(0.05)),
            "p95": float(series.quantile(0.95)),
            "n_positive": int((series > 0).sum()),
            "n_zero": int((series == 0).sum()),
            "n_negative": int((series < 0).sum()),
        }

    margin_bins = pd.cut(
        delta_f1,
        bins=[-np.inf, -0.01, -0.007, -0.005, -NEAR_TIE_F1_EPS, 0.0, np.inf],
        labels=[
            "deficit_gt_0.010",
            "deficit_0.007_to_0.010",
            "deficit_0.005_to_0.007",
            "deficit_eps_to_0.005",
            "near_tie_non_positive",
            "would_promote_positive",
        ],
    )

    return {
        "n_retraining_events": n,
        "n_promotions": int(table["candidate_promoted"].sum()),
        "n_rejections": int(table["candidate_rejected"].sum()),
        "promotion_rule": "candidate_f1 > current_f1",
        "candidates_consistently_underperformed_on_f1": bool((delta_f1 < 0).all()),
        "any_exact_f1_ties": bool((delta_f1 == 0).any()),
        "any_near_ties_abs_le_eps": bool((delta_f1.abs() <= NEAR_TIE_F1_EPS).any()),
        "near_tie_eps": NEAR_TIE_F1_EPS,
        "average_delta_f1": float(delta_f1.mean()),
        "average_delta_precision": float(delta_precision.mean()),
        "average_delta_recall": float(delta_recall.mean()),
        "average_delta_roc_auc": float(delta_roc.mean()),
        "average_delta_pr_auc": None,
        "delta_f1": _metric_block(delta_f1),
        "delta_precision": _metric_block(delta_precision),
        "delta_recall": _metric_block(delta_recall),
        "delta_roc_auc": _metric_block(delta_roc),
        "rejection_margin_distribution": {
            str(k): int(v) for k, v in margin_bins.value_counts(dropna=False).items()
        },
        "dominant_failure_mode_counts": {
            str(k): int(v)
            for k, v in table["dominant_failure_mode"].value_counts().items()
        },
        "by_tier": {
            tier: {
                "n_rejections": int((table["tier"] == tier).sum()),
                "average_delta_f1": float(
                    table.loc[table["tier"] == tier, "delta_f1"].mean()
                ),
                "average_delta_recall": float(
                    table.loc[table["tier"] == tier, "delta_recall"].mean()
                ),
                "average_delta_precision": float(
                    table.loc[table["tier"] == tier, "delta_precision"].mean()
                ),
                "mean_retraining_duration_seconds": float(
                    table.loc[table["tier"] == tier, "retraining_duration_seconds"].mean()
                ),
            }
            for tier in TIER_ORDER
            if (table["tier"] == tier).any()
        },
        "interpretation": {
            "verdict": (
                "Every candidate was rejected because validation F1 was strictly "
                "below the deployed F1; there were no F1 ties and no near-ties "
                f"(eps={NEAR_TIE_F1_EPS})."
                if (delta_f1 < -NEAR_TIE_F1_EPS).all()
                else "See margin distribution for tie/near-tie structure."
            ),
            "secondary_pattern": (
                "Candidates typically underperformed on precision, recall, and "
                "ROC-AUC together; a minority improved recall but still lost F1 "
                "because precision fell."
                if int((delta_recall > 0).sum()) > 0
                else "Candidates underperformed on F1 with no recall gains."
            ),
        },
    }


def plot_rejection_figures(table: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Publication figures for rejection margins and secondary deltas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.hist(table["delta_f1"], bins=30, color="#C62828", edgecolor="#2F4F4F")
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.2, label="Promotion threshold (ΔF1=0)")
    ax.set_xlabel("ΔF1 (candidate − deployed)")
    ax.set_ylabel("Number of retraining events")
    ax.set_title("Distribution of rejection margins (validation F1)", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    path = out_dir / "rejection_margin_f1_hist.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, col, title in zip(
        axes,
        ["delta_precision", "delta_recall", "delta_roc_auc"],
        ["ΔPrecision", "ΔRecall", "ΔROC-AUC"],
    ):
        ax.hist(table[col].dropna(), bins=25, color="#1565C0", edgecolor="#2F4F4F")
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Secondary metric deltas (candidate − deployed)", fontweight="bold")
    path = out_dir / "secondary_metric_deltas_hist.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for tier, color in zip(TIER_ORDER, ["#90CAF9", "#FFB74D", "#E57373"]):
        subset = table[table["tier"] == tier]
        if subset.empty:
            continue
        ax.scatter(
            subset["adaptive_dataset_size"],
            subset["delta_f1"],
            s=18,
            alpha=0.75,
            label=tier.title(),
            color=color,
            edgecolors="#2F4F4F",
            linewidths=0.3,
        )
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Adaptive dataset size at retrain")
    ax.set_ylabel("ΔF1 (candidate − deployed)")
    ax.set_title("Rejection margin vs adaptive dataset growth", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    path = out_dir / "delta_f1_vs_adaptive_size.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    mode_counts = table["dominant_failure_mode"].value_counts()
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    ax.barh(mode_counts.index.astype(str), mode_counts.values, color="#6A1B9A", edgecolor="#2F4F4F")
    ax.set_xlabel("Count of rejected candidates")
    ax.set_title("Dominant secondary failure modes", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    path = out_dir / "dominant_failure_modes.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    return written


def write_markdown_report(
    table: pd.DataFrame,
    summary: Mapping[str, Any],
    assumptions: RejectionAnalysisAssumptions,
    path: Path,
) -> None:
    """Human-readable rejection analysis for the dissertation appendix."""
    lines = [
        "# NB09 Candidate Rejection Analysis",
        "",
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        "",
        "- Adaptive protocol **unchanged**.",
        "- Promotion rule **unchanged**: `candidate_f1 > current_f1`.",
        "- Drift detection **unchanged**.",
        "- This document explains observed rejections; it does not propose rule changes.",
        "",
        "## Assumptions / limitations",
        "",
        f"- Comparison source: `{assumptions.comparison_source}`",
        f"- PR-AUC in comparison payload: `{assumptions.pr_auc_in_comparison_payload}`",
        f"- {assumptions.pr_auc_note}",
        "",
        "## Aggregate summary",
        "",
        f"- Retraining events analysed: **{summary['n_retraining_events']}**",
        f"- Promotions: **{summary['n_promotions']}**",
        f"- Rejections: **{summary['n_rejections']}**",
        f"- Average ΔF1: **{summary['average_delta_f1']:.6f}**",
        f"- Average ΔPrecision: **{summary['average_delta_precision']:.6f}**",
        f"- Average ΔRecall: **{summary['average_delta_recall']:.6f}**",
        f"- Average ΔROC-AUC: **{summary['average_delta_roc_auc']:.6f}**",
        f"- Average ΔPR-AUC: **unavailable** (not persisted)",
        f"- Exact F1 ties: **{summary['any_exact_f1_ties']}**",
        f"- Near-ties (|ΔF1| ≤ {summary['near_tie_eps']}): **{summary['any_near_ties_abs_le_eps']}**",
        f"- Candidates consistently underperformed on F1: **{summary['candidates_consistently_underperformed_on_f1']}**",
        "",
        "### Interpretation",
        "",
        summary["interpretation"]["verdict"],
        "",
        summary["interpretation"]["secondary_pattern"],
        "",
        "### Rejection margin distribution (ΔF1)",
        "",
        "```json",
        json.dumps(summary["rejection_margin_distribution"], indent=2),
        "```",
        "",
        "### Dominant failure modes",
        "",
        "```json",
        json.dumps(summary["dominant_failure_mode_counts"], indent=2),
        "```",
        "",
        "### By stream tier",
        "",
        "```json",
        json.dumps(summary["by_tier"], indent=2),
        "```",
        "",
        "## Formal rejection reason (every event)",
        "",
        "Promotion requires **strict** improvement: `candidate_f1 > current_f1`.",
        "Every rejected candidate failed this gate (`candidate_is_better = false`,",
        "comparator reason: `Current model retained`).",
        "",
        "## Per-event table",
        "",
        "See `rejection_events.csv` for the full event-level extract",
        "(metrics, deltas, adaptive size, class mix, drift stats, duration,",
        "dominant failure mode).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_rejection_analysis(
    *,
    nb09_dir: Path = NB09_DIR,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Execute the full rejection analysis and write artefacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assumptions = RejectionAnalysisAssumptions()

    events = load_retraining_events(Path(nb09_dir) / "cycles")
    verified = load_verified_stats_index(
        Path(nb09_dir) / "adaptive_artefacts" / "verified_stats"
    )
    table = build_rejection_table(events, verified)
    summary = summarise_rejections(table)

    table_path = out_dir / "rejection_events.csv"
    table.to_csv(table_path, index=False)

    summary_path = out_dir / "rejection_summary.json"
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "assumptions": asdict(assumptions),
        "summary": summary,
        "n_events": len(table),
        "table_path": str(table_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    summary_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    md_path = out_dir / "rejection_analysis.md"
    write_markdown_report(table, summary, assumptions, md_path)
    figures = plot_rejection_figures(table, out_dir / "figures")

    # Compact aggregate CSV for tables chapter.
    agg_rows = [
        {
            "metric": "delta_f1",
            "mean": summary["average_delta_f1"],
            **{k: summary["delta_f1"][k] for k in ("std", "min", "max", "median")},
        },
        {
            "metric": "delta_precision",
            "mean": summary["average_delta_precision"],
            **{k: summary["delta_precision"][k] for k in ("std", "min", "max", "median")},
        },
        {
            "metric": "delta_recall",
            "mean": summary["average_delta_recall"],
            **{k: summary["delta_recall"][k] for k in ("std", "min", "max", "median")},
        },
        {
            "metric": "delta_roc_auc",
            "mean": summary["average_delta_roc_auc"],
            **{k: summary["delta_roc_auc"][k] for k in ("std", "min", "max", "median")},
        },
        {
            "metric": "delta_pr_auc",
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "median": None,
        },
    ]
    pd.DataFrame(agg_rows).to_csv(out_dir / "aggregate_metric_deltas.csv", index=False)

    logger.info(
        "Rejection analysis complete | events=%d | mean_delta_f1=%.6f | out=%s",
        len(table),
        summary["average_delta_f1"],
        out_dir,
    )
    return {
        "summary": summary,
        "n_events": len(table),
        "out_dir": str(out_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "figures": [str(p.relative_to(PROJECT_ROOT)).replace("\\", "/") for p in figures],
        "markdown": str(md_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


__all__ = [
    "OUT_DIR",
    "run_rejection_analysis",
]
