#!/usr/bin/env python3
"""Generate and execute Notebook 15 — Experiment H (artefact-only reload)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "15_experiment_h_reduced_baseline_adaptation.ipynb"
REPORT_DIR = PROJECT_ROOT / "reports" / "experiment_h"
DATA_DIR = PROJECT_ROOT / "data" / "experiment_h"
FIG_DIR = REPORT_DIR / "figures"


def _md(text: str) -> dict:
    import nbformat as nbf

    return nbf.v4.new_markdown_cell(text)


def _code(text: str) -> dict:
    import nbformat as nbf

    return nbf.v4.new_code_cell(text)


def build_notebook() -> dict:
    root = str(PROJECT_ROOT).replace("\\", "/")
    cells: list[dict] = []

    cells.append(
        _md(
            "# Notebook 15 — Experiment H: Reduced Baseline Adaptation\n\n"
            "**Artefact-only research record.** This notebook loads persisted Experiment H "
            "outputs under `reports/experiment_h/` and `data/experiment_h/`. It does **not** "
            "train models, rebuild the reduced baseline, rerun adaptive temporal evaluation, "
            "or modify frozen Notebook 14 endpoint datasets."
        )
    )

    cells.append(
        _md(
            "## 1. Research question\n\n"
            "Does reducing redundant majority-class baseline dominance make adaptive "
            "recent + replay samples more effective?\n\n"
            "Experiment H tests whether shrinking the static baseline from 850,868 to "
            "200,000 rows (while retaining all phishing rows and 100% benign FE-v2 vectors) "
            "increases adaptive training-corpus representation and improves recent holdout "
            "performance relative to H-Baseline within the reduced-baseline regime."
        )
    )

    cells.append(
        _md(
            "## 2. Motivation: baseline dominance / adaptive-sample dilution\n\n"
            "Under the full baseline (Experiment G), adaptive samples represent approximately "
            "**1.73%** of the training corpus at saturation (R=10,000 + M=5,000 over O_full). "
            "Under the reduced baseline, the same adaptive window represents approximately "
            "**6.98%** — a ~4× increase in **training-corpus row share**.\n\n"
            "> **Important:** Row percentage is training-corpus representation, not proven "
            "XGBoost model influence."
        )
    )

    cells.append(
        _code(
            '''from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display, Image

PROJECT_ROOT = Path(r"''' + root + '''")
REPORT_DIR = PROJECT_ROOT / "reports/experiment_h"
DATA_DIR = PROJECT_ROOT / "data/experiment_h"
FIG_DIR = REPORT_DIR / "figures"
CONFIG = json.loads((REPORT_DIR / "configuration.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((DATA_DIR / "reduced_baseline_manifest.json").read_text(encoding="utf-8"))
SUMMARY = json.loads((REPORT_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
BOOTSTRAP = json.loads((REPORT_DIR / "bootstrap_results.json").read_text(encoding="utf-8"))
BASELINE_VS_V1 = json.loads((REPORT_DIR / "baseline_vs_v1.json").read_text(encoding="utf-8"))

def show_fig(name: str) -> None:
    path = FIG_DIR / name
    if path.exists():
        display(Markdown(f"**Figure:** `{name}`"))
        display(Image(filename=str(path)))
    else:
        display(Markdown(f"*Figure not found: `{name}`*"))

print("Artefact reload OK — no training imports loaded.")
'''
        )
    )

    cells.append(_md("## 3. Original baseline composition"))
    cells.append(
        _code(
            """audit = pd.read_csv(REPORT_DIR / "reduced_baseline_audit.csv")
full_row = audit[audit["corpus"] == "O_full"].iloc[0]
display(audit)
display(Markdown(
    f"Original baseline: **{int(full_row['total_rows']):,}** rows "
    f"({int(full_row['benign_rows']):,} benign / {int(full_row['phishing_rows']):,} phishing), "
    f"ratio **{full_row['benign_phishing_ratio']:.2f}:1**, "
    f"phishing prevalence **{full_row['phishing_pct']*100:.2f}%**."
))
show_fig("h01_baseline_composition.png")"""
        )
    )

    cells.append(_md("## 4. Reduced baseline construction (Strategy C, seed=42)"))
    cells.append(
        _code(
            """red_row = audit[audit["corpus"] == "O_reduced"].iloc[0]
manifest_df = pd.DataFrame([{
    "total_rows": MANIFEST["total_rows"],
    "benign_rows": MANIFEST["benign_rows"],
    "phishing_rows": MANIFEST["phishing_rows"],
    "benign_phishing_ratio": MANIFEST["benign_phishing_ratio"],
    "phishing_prevalence": MANIFEST["phishing_prevalence"],
    "sampling_strategy": MANIFEST["sampling_strategy"],
    "seed": MANIFEST["seed"],
    "benign_vector_coverage": MANIFEST["benign_vector_coverage"],
    "parquet_sha256": MANIFEST["parquet_sha256"],
}])
display(manifest_df.T)
display(Markdown(
    f"Frozen reduced baseline: **{int(red_row['total_rows']):,}** rows "
    f"({int(red_row['benign_rows']):,} benign / {int(red_row['phishing_rows']):,} phishing). "
    f"All original phishing rows retained. Strategy C inverse-frequency fill, seed=42."
))"""
        )
    )

    cells.append(_md("## 5. FE-v2 redundancy and vector retention"))
    cells.append(
        _code(
            """display(Markdown(
    f"| Corpus | Total rows | Benign unique FE-v2 | Phishing unique FE-v2 | Total unique FE-v2 | Redundancy % |\\n"
    f"|---|---:|---:|---:|---:|---:|\\n"
    f"| O_full | {int(full_row['total_rows']):,} | {int(full_row['benign_unique_vectors']):,} | "
    f"{int(full_row['phishing_unique_vectors']):,} | {int(full_row['unique_fe_vectors']):,} | "
    f"{full_row['feature_vector_redundancy_pct']:.1f}% |\\n"
    f"| O_reduced | {int(red_row['total_rows']):,} | {int(red_row['benign_unique_vectors']):,} | "
    f"{int(red_row['phishing_unique_vectors']):,} | {int(red_row['unique_fe_vectors']):,} | "
    f"{red_row['feature_vector_redundancy_pct']:.1f}% |"
))
coverage = MANIFEST["benign_vector_coverage"]
display(Markdown(f"**Benign FE-v2 vector coverage:** {coverage*100:.0f}% ({int(red_row['benign_unique_vectors'])} / {int(full_row['benign_unique_vectors'])} vectors retained)."))
show_fig("h02_fe_vector_retention.png")"""
        )
    )

    cells.append(_md("## 6. Class-distribution change (confound)"))
    cells.append(
        _code(
            """display(Markdown(
    "**Original:** ratio {:.2f}:1, phishing prevalence {:.2f}%  \\n"
    "**Reduced:** ratio {:.2f}:1, phishing prevalence {:.2f}%  \\n\\n"
    "Experiment H changes **both** baseline corpus size **and** class composition. "
    "Any improvement cannot be attributed solely to reduced adaptive-sample dilution.".format(
        full_row["benign_phishing_ratio"], full_row["phishing_pct"] * 100,
        red_row["benign_phishing_ratio"], red_row["phishing_pct"] * 100,
    )
))"""
        )
    )

    cells.append(_md("## 7. Adaptive training-corpus representation (~1.73% → ~6.98%)"))
    cells.append(
        _code(
            """full_adaptive_pct = 15000 / (850868 + 15000) * 100
reduced_adaptive_pct = 15000 / (200000 + 15000) * 100
display(pd.DataFrame({
    "regime": ["G full baseline (O_full)", "H reduced baseline (O_reduced)"],
    "O_rows": [850868, 200000],
    "R_plus_M": [15000, 15000],
    "adaptive_representation_pct": [full_adaptive_pct, reduced_adaptive_pct],
}))
show_fig("h03_adaptive_representation.png")"""
        )
    )

    cells.append(_md("## 8. H-Baseline evaluation (historical validation)"))
    cells.append(
        _code(
            """historical = pd.read_csv(REPORT_DIR / "historical_metrics.csv")
display(historical)
display(Markdown(f"**H-Baseline historical validation F1:** {historical.iloc[0]['f1']:.4f}"))"""
        )
    )

    cells.append(_md("## 9. v1.0 vs H-Baseline (corpus reduction + class-prior effect)"))
    cells.append(
        _code(
            """v1 = BASELINE_VS_V1["v1_0"]
hb = BASELINE_VS_V1["h_baseline"]
cmp = pd.DataFrame([
    {"model": "v1.0", "f1": v1["f1"], "precision": v1["precision"], "recall": v1["recall"],
     "fp": v1["fp"], "fn": v1["fn"], "predicted_positive_rate": v1["predicted_positive_rate"],
     "mean_probability": v1["mean_probability"]},
    {"model": "H-Baseline", "f1": hb["f1"], "precision": hb["precision"], "recall": hb["recall"],
     "fp": hb["fp"], "fn": hb["fn"], "predicted_positive_rate": hb["predicted_positive_rate"],
     "mean_probability": hb["mean_probability"]},
])
display(cmp)
display(Markdown(
    f"ΔF1 (H-Baseline − v1.0): **{BASELINE_VS_V1['delta_f1']:+.4f}** — "
    f"H-Baseline retained approximately the same historical performance as v1.0 despite "
    f"removing ~650k redundant benign rows."
))"""
        )
    )

    cells.append(_md("## 10. Class-prior / probability-shift diagnostic"))
    cells.append(
        _code(
            """display(Markdown(
    f"| Model | Mean P(phishing) | Median P(phishing) | Predicted-positive rate |\\n"
    f"|---|---:|---:|---:|\\n"
    f"| v1.0 | {v1['mean_probability']:.4f} | {v1['median_probability']:.4f} | {v1['predicted_positive_rate']:.4f} |\\n"
    f"| H-Baseline | {hb['mean_probability']:.4f} | {hb['median_probability']:.4f} | {hb['predicted_positive_rate']:.4f} |"
))
prob_path = REPORT_DIR / "probability_shift_samples.csv"
if prob_path.exists():
    show_fig("h09_probability_shift.png")
else:
    fig, ax = plt.subplots(figsize=(8, 4))
    models = ["v1.0", "H-Baseline"]
    means = [v1["mean_probability"], hb["mean_probability"]]
    ax.bar(models, means, color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("Mean P(phishing) on validation")
    ax.set_title("Probability shift diagnostic (from persisted baseline_vs_v1.json)")
    for i, m in enumerate(means):
        ax.text(i, m + 0.002, f"{m:.4f}", ha="center")
    plt.tight_layout()
    plt.show()
    display(Markdown("*Note: full probability histogram unavailable; mean shift shown from persisted metrics.*"))"""
        )
    )

    cells.append(_md("## 11. H-Adaptive protocol"))
    cells.append(
        _code(
            """display(Markdown(open(REPORT_DIR / "preregistration.md", encoding="utf-8").read()))
display(pd.Series({
    "architecture": CONFIG["h_adaptive_corpus"],
    "W (recent window)": CONFIG["rwr_window_size"],
    "M (replay memory)": CONFIG["replay_memory_size"],
    "replay_seed": CONFIG["replay_seed"],
    "holdout H": CONFIG["recent_holdout_size"],
    "threshold": CONFIG["decision_threshold"],
    "frozen_stream_sha256": CONFIG["frozen_stream_sha256"],
}))"""
        )
    )

    cells.append(_md("## 12. Temporal evaluation protocol"))
    cells.append(
        _code(
            """temporal = pd.read_csv(REPORT_DIR / "temporal_metrics.csv")
sat = temporal[temporal["eligible_adaptive_count"].fillna(0) >= 10000].copy()
display(Markdown(
    f"**Total evaluations:** {len(temporal)}  \\n"
    f"**Saturated evaluations (W≥10k):** {len(sat)}  \\n"
    f"Protocol: H=500 temporal holdout, matched Experiment G schedule."
))
display(sat[["train_end_global_index", "h_baseline_recent_f1", "h_adaptive_recent_f1", "paired_delta_recent_f1"]].head())"""
        )
    )

    cells.append(_md("## 13. Leakage audit"))
    cells.append(
        _code(
            """leak = pd.read_csv(REPORT_DIR / "leakage_audit.csv")
display(leak["valid"].value_counts().rename("count"))
display(leak["overlap_count"].describe())
violations = int((leak["overlap_count"] > 0).sum())
display(Markdown(f"**Leakage violations (overlap_count > 0):** {violations}"))"""
        )
    )

    cells.append(_md("## 14. H-Baseline recent performance (December holdouts)"))
    cells.append(
        _code(
            """baseline_recent = sat["h_baseline_recent_f1"]
display(baseline_recent.describe().to_frame("H-Baseline recent F1"))
display(Markdown(f"**Mean H-Baseline recent F1:** {baseline_recent.mean():.4f}"))"""
        )
    )

    cells.append(_md("## 15. H-Adaptive recent performance"))
    cells.append(
        _code(
            """adaptive_recent = sat["h_adaptive_recent_f1"]
display(adaptive_recent.describe().to_frame("H-Adaptive recent F1"))
display(Markdown(f"**Mean H-Adaptive recent F1:** {adaptive_recent.mean():.4f}"))
show_fig("h04_recent_f1_over_time.png")"""
        )
    )

    cells.append(_md("## 16. Paired ΔRecent F1 (primary endpoint)"))
    cells.append(
        _code(
            """delta = sat["paired_delta_recent_f1"]
display(delta.describe().to_frame("ΔRecent F1 (H-Adaptive − H-Baseline)"))
primary = SUMMARY["primary_endpoint"]
display(Markdown(
    f"### Primary result\\n\\n"
    f"- **Mean paired ΔRecent F1:** {primary['mean']:.4f}\\n"
    f"- **Median:** {primary['median']:.4f}\\n"
    f"- **Std:** {primary['std']:.4f}\\n"
    f"- **Min / Max:** {primary['min']:.4f} / {primary['max']:.4f}\\n"
    f"- **N evaluations:** {int(primary['n_evaluations'])}"
))
show_fig("h05_paired_delta_recent_f1.png")"""
        )
    )

    cells.append(_md("## 17. Bootstrap analysis (B=2000, seed=42)"))
    cells.append(
        _code(
            """boot = BOOTSTRAP["primary_delta_recent_h_adaptive_minus_baseline"]
display(pd.Series(boot))
display(Markdown(
    f"**95% bootstrap CI:** [{boot['bootstrap_ci_low']:.4f}, {boot['bootstrap_ci_high']:.4f}]"
))
show_fig("h13_bootstrap_ci.png")"""
        )
    )

    cells.append(_md("## 18. Precision / recall analysis"))
    cells.append(
        _code(
            """pr = sat[["h_baseline_recent_precision", "h_baseline_recent_recall",
                     "h_adaptive_recent_precision", "h_adaptive_recent_recall"]].mean()
display(pd.DataFrame({
    "metric": ["precision", "recall"],
    "H-Baseline": [pr["h_baseline_recent_precision"], pr["h_baseline_recent_recall"]],
    "H-Adaptive": [pr["h_adaptive_recent_precision"], pr["h_adaptive_recent_recall"]],
    "delta (Adaptive − Baseline)": [
        pr["h_adaptive_recent_precision"] - pr["h_baseline_recent_precision"],
        pr["h_adaptive_recent_recall"] - pr["h_baseline_recent_recall"],
    ],
}))
show_fig("h06_precision_recall_over_time.png")"""
        )
    )

    cells.append(_md("## 19. FP / FN mechanism"))
    cells.append(
        _code(
            """error = pd.read_csv(REPORT_DIR / "error_decomposition.csv")
err_mean = error.groupby("model")[["tp", "tn", "fp", "fn", "f1", "precision", "recall"]].mean()
display(err_mean)
display(Markdown(
    "Interpretation from persisted artefacts: H-Adaptive improvement on recent holdouts "
    "is primarily associated with **fewer false positives** while trading some recall "
    "(verify exact values in table above)."
))
show_fig("h07_fp_fn_decomposition.png")"""
        )
    )

    cells.append(_md("## 20. Historical stability"))
    cells.append(
        _code(
            """stability_rate = SUMMARY["stability_pass_rate"]
guard = SUMMARY["stability_guard"]
display(Markdown(
    f"Pre-registered stability guard: historical F1 ≥ H-Baseline − {guard}\\n\\n"
    f"**Pass rate:** {stability_rate*100:.1f}% ({int(sat['stability_pass'].sum())}/{len(sat)} evals)"
))
show_fig("h10_historical_stability.png")"""
        )
    )

    cells.append(_md("## 21. Experiment G comparison (secondary reference)"))
    cells.append(
        _code(
            """g_path = REPORT_DIR / "g_vs_h_comparison.csv"
if g_path.exists():
    gcmp = pd.read_csv(g_path)
    g_mean = gcmp["g_candidate_recent_f1"].mean()
    h_mean = gcmp["h_adaptive_recent_f1"].mean()
    delta_hg = gcmp["delta_h_vs_g_recent_f1"].mean()
    display(pd.DataFrame({
        "metric": ["mean recent F1 (Dec matched blocks)"],
        "G": [g_mean],
        "H-Adaptive": [h_mean],
        "H − G": [delta_hg],
    }))
    display(Markdown(
        "H did **not** materially outperform G on December matched temporal blocks. "
        "Endpoint performance on January/Mix remains approximately comparable (see §22)."
    ))
    show_fig("h11_g_vs_h_temporal.png")
else:
    display(Markdown("G comparison artefact not found."))"""
        )
    )

    cells.append(_md("## 22. Frozen endpoint evaluation (Notebook 14 sets — post-hoc)"))
    cells.append(
        _code(
            """endpoint = pd.read_csv(REPORT_DIR / "endpoint_comparison.csv")
f1_table = endpoint.pivot(index="model", columns="world", values="f1")
display(Markdown("### Central result table — F1"))
display(f1_table.round(4))
display(Markdown("### Precision"))
display(endpoint.pivot(index="model", columns="world", values="precision").round(4))
display(Markdown("### Recall"))
display(endpoint.pivot(index="model", columns="world", values="recall").round(4))
display(Markdown("### Confusion counts (TP / TN / FP / FN)"))
for world in ["historical", "recent", "mixed"]:
    sub = endpoint[endpoint["world"] == world].set_index("model")[["tp", "tn", "fp", "fn"]]
    display(Markdown(f"**{world.title()}**"))
    display(sub)
show_fig("h12_endpoint_three_world.png")"""
        )
    )

    cells.append(_md("## 23. Central model comparison (descriptive)"))
    cells.append(
        _code(
            """models_order = ["v1.0", "F", "G", "H-Baseline", "H-Adaptive"]
central = endpoint.pivot(index="model", columns="world", values="f1").reindex(models_order)
display(central.round(4))
display(Markdown(
    "This table is **descriptive/secondary** for Experiment H. "
    "Do not automatically declare the highest-scoring model the permanent final architecture."
))"""
        )
    )

    cells.append(_md("## 24. Interpretation: adaptive representation vs class-prior change"))
    cells.append(
        _md(
            "**Question A — Did H-Adaptive outperform H-Baseline?**  \n"
            "Load primary endpoint from artefacts (§16–17).\n\n"
            "**Question B — Was the gain larger than under full baseline?**  \n"
            "H shows a substantially larger *within-regime* adaptive improvement over H-Baseline. "
            "Do **not** interpret this as a multiplicative gain vs Experiment G (+0.021); "
            "reference models and training distributions differ.\n\n"
            "**Question C — Did H beat G?**  \n"
            "December matched blocks: approximately comparable (H slightly lower). "
            "January Recent_Final and Mixed_Final: approximately tied.\n\n"
            "**Question D — Mechanism?**  \n"
            "Both **changed class prior** (6.13% → 26.06% phishing in O_reduced) and "
            "**increased adaptive representation** (~1.73% → ~6.98%) changed simultaneously. "
            "Precision/recall and FP/FN patterns (§18–19) suggest adaptive training reduces FP "
            "under the reduced baseline, but the effect cannot be attributed solely to dilution reduction."
        )
    )

    cells.append(_md("## 25. Limitations"))
    cells.append(
        _md(
            "- Class-prior confound: O_reduced changes phishing prevalence, not just corpus size.\n"
            "- Row % ≠ model influence: adaptive representation is corpus share, not proven gradient share.\n"
            "- H-Baseline ≠ primary control for v1.0 comparison; within-H paired comparison is primary.\n"
            "- January 2023 (Recent_Final) scored only after H endpoint freeze.\n"
            "- Redundancy finding applies to FE v2 on this dataset only.\n"
            "- Experiment H is one controlled hypothesis test, not the final URL experiment."
        )
    )

    cells.append(_md("## 26. Experiment H hypothesis verdict"))
    cells.append(
        _code(
            """display(Markdown(f"## **Experiment H verdict: {SUMMARY['verdict']}**"))
display(Markdown(open(REPORT_DIR / "experiment_summary.md", encoding="utf-8").read()))
display(Markdown(
    "**Supported:** Within the reduced-baseline configuration, replay-based adaptive training "
    "produced a statistically supported recent-F1 improvement over H-Baseline while satisfying "
    "the pre-registered historical stability criterion.\\n\\n"
    "**Not established:** reduced baseline universally better than full baseline; "
    "H definitively better than G; adaptive-data dilution alone caused prior limitations; "
    "class-prior change had no effect."
))"""
        )
    )

    cells.append(_md("## 27. Safe dissertation claim"))
    cells.append(
        _code(
            """full_n = int(full_row["total_rows"])
red_n = int(red_row["total_rows"])
benign_cov = int(red_row["benign_unique_vectors"])
benign_total = int(full_row["benign_unique_vectors"])
display(Markdown(
    f'Experiment H showed that reducing redundant majority-class baseline representation from '
    f'{full_n:,} to {red_n:,} rows while retaining FE-v2 feature diversity '
    f'({benign_cov}/{benign_total} benign vectors, {MANIFEST["benign_vector_coverage"]*100:.0f}% coverage) '
    f'preserved historical baseline performance (H-Baseline F1 {hb["f1"]:.3f} vs v1.0 {v1["f1"]:.3f}) '
    f'and increased the relative representation of adaptive samples (~{full_adaptive_pct:.2f}% → ~{reduced_adaptive_pct:.2f}%). '
    f'Within this reduced-baseline regime, replay-based adaptation produced a statistically supported '
    f'improvement on recent temporal holdouts (mean ΔRecent F1 {primary["mean"]:.3f}, '
    f'95% CI [{boot["bootstrap_ci_low"]:.3f}, {boot["bootstrap_ci_high"]:.3f}]). '
    f'However, endpoint performance remained approximately comparable to the full-baseline replay '
    f'architecture (G recent F1 {endpoint[endpoint["model"]=="G"]["f1"].iloc[1]:.3f} vs '
    f'H-Adaptive {endpoint[endpoint["model"]=="H-Adaptive"]["f1"].iloc[1]:.3f}), and the effect '
    f'cannot be attributed solely to reduced adaptive-data dilution because baseline class '
    f'prevalence also changed ({full_row["phishing_pct"]*100:.2f}% → {red_row["phishing_pct"]*100:.2f}%).'
))"""
        )
    )

    cells.append(_md("## 28. Claims NOT supported"))
    cells.append(
        _md(
            "Experiment H does **NOT** establish:\n\n"
            "- \"850k training rows caused adaptive failure.\"\n"
            "- \"H is definitively better than G.\"\n"
            "- \"Adaptive influence increased exactly 4×.\"\n"
            "- \"Class imbalance was solved.\"\n"
            "- \"Reduced baseline size alone caused the improvement.\"\n"
            "- \"The model is production-ready.\"\n"
            "- \"The URL pipeline is complete.\""
        )
    )

    cells.append(_md("## 29. Experiment H conclusion"))
    cells.append(
        _code(
            """display(Markdown(
    f"Experiment H is a **controlled exploratory experiment** testing one hypothesis about "
    f"baseline dominance and adaptive-sample dilution. Verdict: **{SUMMARY['verdict']}** for the "
    f"within-H primary endpoint (mean ΔRecent F1 = {primary['mean']:.4f}, "
    f"95% CI [{boot['bootstrap_ci_low']:.4f}, {boot['bootstrap_ci_high']:.4f}]). "
    f"It does not close the URL research pipeline or select a final production architecture."
))

# Training class composition figure
show_fig("h08_training_phishing_prevalence.png")

# Remaining persisted figures
for name in sorted(FIG_DIR.glob("*.png")):
    if name.name not in {
        "h01_baseline_composition.png", "h02_fe_vector_retention.png", "h03_adaptive_representation.png",
        "h04_recent_f1_over_time.png", "h05_paired_delta_recent_f1.png", "h06_precision_recall_over_time.png",
        "h07_fp_fn_decomposition.png", "h08_training_phishing_prevalence.png", "h09_probability_shift.png",
        "h10_historical_stability.png", "h11_g_vs_h_temporal.png", "h12_endpoint_three_world.png",
        "h13_bootstrap_ci.png",
    }:
        show_fig(name.name)

class_comp = pd.read_csv(REPORT_DIR / "class_composition.csv")
display(Markdown("### Training class composition (tail)"))
display(class_comp.tail())"""
        )
    )

    import nbformat as nbf

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.12.0"}
    return nb


def verify_artefacts() -> list[str]:
    required = [
        DATA_DIR / "reduced_baseline_manifest.json",
        REPORT_DIR / "reduced_baseline_audit.csv",
        REPORT_DIR / "temporal_metrics.csv",
        REPORT_DIR / "bootstrap_results.json",
        REPORT_DIR / "experiment_summary.json",
        REPORT_DIR / "endpoint_comparison.csv",
        REPORT_DIR / "leakage_audit.csv",
        REPORT_DIR / "error_decomposition.csv",
        REPORT_DIR / "baseline_vs_v1.json",
        REPORT_DIR / "g_vs_h_comparison.csv",
        REPORT_DIR / "historical_metrics.csv",
        REPORT_DIR / "class_composition.csv",
        REPORT_DIR / "configuration.json",
        REPORT_DIR / "preregistration.md",
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]
    return missing


def main() -> None:
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    missing = verify_artefacts()
    if missing:
        print("Missing artefacts:", missing)
        sys.exit(1)

    nb = build_notebook()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf = nb
    nbformat.write(nbf, NOTEBOOK_PATH)
    print("Wrote", NOTEBOOK_PATH)

    ep = ExecutePreprocessor(timeout=900, kernel_name="python3")
    ep.preprocess(nbf, {"metadata": {"path": str(PROJECT_ROOT)}})
    nbformat.write(nbf, NOTEBOOK_PATH)
    print("Executed", NOTEBOOK_PATH)

    code_cells = [c for c in nbf.cells if c.cell_type == "code"]
    with_outputs = sum(1 for c in code_cells if c.get("outputs"))
    failed = sum(
        1
        for c in code_cells
        for o in c.get("outputs", [])
        if o.get("output_type") == "error"
    )
    fig_count = sum(
        1
        for c in code_cells
        for o in c.get("outputs", [])
        if o.get("output_type") in ("display_data", "execute_result")
        and any("image/png" in o.get("data", {}) for _ in [1])
    ) + sum(
        1
        for c in code_cells
        for o in c.get("outputs", [])
        if o.get("output_type") == "display_data" and "image/png" in o.get("data", {})
    )
    size_kb = NOTEBOOK_PATH.stat().st_size / 1024
    print(f"code_cells={len(code_cells)} with_outputs={with_outputs} failed={failed} size_kb={size_kb:.1f}")


if __name__ == "__main__":
    main()
