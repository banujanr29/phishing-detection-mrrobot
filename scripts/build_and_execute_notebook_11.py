"""Build and execute Notebook 11 — Experiment E-dev (DDAP) analysis.

Loads persisted artefacts from ``reports/experiment_e/dev/``.
Does NOT rerun the experiment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "11_experiment_e_dual_distribution_promotion.ipynb"
REPORT_DIR = PROJECT_ROOT / "reports" / "experiment_e" / "dev"
FIGURES_DIR = REPORT_DIR / "figures"

NOTEBOOK_SOURCE = r'''
# --- Setup (artefact loading only; no experiment rerun) ---
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

PROJECT_ROOT = Path(r"__PROJECT_ROOT__")
REPORT_DIR = PROJECT_ROOT / "reports" / "experiment_e" / "dev"
FIGURES_DIR = REPORT_DIR / "figures"

assert REPORT_DIR.exists(), f"Missing artefacts: {REPORT_DIR}"
assert (REPORT_DIR / "experiment_summary.json").exists()

with (REPORT_DIR / "configuration.json").open(encoding="utf-8") as f:
    config = json.load(f)
with (REPORT_DIR / "experiment_summary.json").open(encoding="utf-8") as f:
    summary = json.load(f)
with (REPORT_DIR / "promotion_statistics.json").open(encoding="utf-8") as f:
    promo = json.load(f)

prereg = (REPORT_DIR / "preregistration.md").read_text(encoding="utf-8") if (REPORT_DIR / "preregistration.md").exists() else ""
comparison = pd.read_csv(REPORT_DIR / "dual_distribution_comparison.csv")
leakage = pd.read_csv(REPORT_DIR / "leakage_audit.csv")
historical = pd.read_csv(REPORT_DIR / "historical_metrics.csv")
recent = pd.read_csv(REPORT_DIR / "recent_metrics.csv")
train_win = pd.read_csv(REPORT_DIR / "candidate_training_windows.csv")
holdout_win = pd.read_csv(REPORT_DIR / "recent_holdout_windows.csv")
promo_events = pd.read_csv(REPORT_DIR / "promotion_events.csv")

pd.set_option("display.max_rows", 25)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

def fmt_table(df: pd.DataFrame, title: str) -> None:
    display(Markdown(f"**{title}**"))
    display(df)

display(Markdown("# Notebook 11 — Experiment E: Dual-Distribution Adaptive Promotion (DDAP)"))
display(Markdown(
    "This notebook **loads persisted E-dev artefacts** only. "
    "It does not retrain models or rerun the streaming experiment."
))
print("Report directory:", REPORT_DIR)
print("Generated (UTC):", summary.get("created_at_utc"))
'''


def _cell_md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _cell_code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": text.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


def build_notebook() -> dict:
    cells = [
        _cell_md(
            "## 1. Motivation from Experiments A–D\n\n"
            "- **Experiment A:** 336 candidates, 0 promotions; mean validation ΔF1 ≈ −0.0069.\n"
            "- **Experiment D-dev:** RWR (W=10,000) removed tier dilution but 0 promotions; mean ΔF1 ≈ −0.0068.\n"
            "- **Post-D root cause:** validation loss is precision-driven (+FP); Hard-regime +0.014 F1 was "
            "**contaminated** (100% overlap between RWR training and regime diagnostic)."
        ),
        _cell_md(
            "## 2. Post-D Leakage Discovery\n\n"
            "Experiment D evaluated candidates on the **same rows** used for RWR training when diagnosing "
            "Hard-regime performance. DDAP fixes this with a **temporal holdout**: train on past, evaluate "
            "on the next H unseen verified samples."
        ),
        _cell_md(
            "## 3. Research Question\n\n"
            "> Can an adaptively retrained candidate outperform the deployed model on **unseen** recent-distribution "
            "samples while preserving acceptable historical (static validation) performance?"
        ),
        _cell_md(
            "## 4. Temporal Train/Holdout Design\n\n"
            "```\n"
            "[past verified ≤ t] → RWR candidate training\n"
            "         ↓ freeze candidate\n"
            "[t+1 … t+H] → recent holdout (NOT in training)\n"
            "         ↓ dual evaluation + promotion\n"
            "holdout becomes training-eligible for future cycles\n"
            "```"
        ),
        _cell_code(
            "display(Markdown('## 5. Pre-Registration (frozen before E-dev)'))\n"
            "prereg_table = pd.DataFrame([\n"
            "    ['H (recent holdout)', config.get('recent_holdout_size', summary['ddap_config']['recent_holdout_size'])],\n"
            "    ['W (RWR window)', config.get('rwr_window_size', summary['ddap_config']['rwr_window_size'])],\n"
            "    ['δ (stability F1 tolerance)', promo['stability_f1_tolerance']],\n"
            "    ['Promotion rule', promo['promotion_rule']],\n"
            "    ['FPR guard', 'Not included'],\n"
            "], columns=['Parameter', 'Value'])\n"
            "fmt_table(prereg_table, 'Pre-registered DDAP parameters')"
        ),
        _cell_code(
            "frozen = pd.DataFrame([\n"
            "    ['FE', config['feature_engineering_contract']],\n"
            "    ['Features', '18 (MODEL_FEATURE_COLUMNS)'],\n"
            "    ['Model', config['model_family']],\n"
            "    ['PPAW', 'Disabled'],\n"
            "    ['MAGG', 'Disabled'],\n"
            "    ['Stream', ' → '.join(config['stream_order'])],\n"
            "    ['Samples', f\"{config['samples_per_tier']:,} per tier\"],\n"
            "    ['Threshold', config['decision_threshold']],\n"
            "], columns=['Component', 'Value'])\n"
            "fmt_table(frozen, '6. Frozen Components')"
        ),
        _cell_code(
            "display(Markdown('## 7. Leakage Audit'))\n"
            "if not leakage.empty:\n"
            "    fmt_table(leakage.round(4), 'Train/holdout overlap audit (required: overlap_count = 0)')\n"
            "    max_overlap = leakage['overlap_count'].max() if 'overlap_count' in leakage.columns else None\n"
            "    display(Markdown(f\"Max overlap count: **{max_overlap}** | Valid evaluations: **{int(leakage['valid'].sum()) if 'valid' in leakage.columns else 'N/A'}**\"))\n"
            "else:\n"
            "    print('No leakage audit rows.')"
        ),
        _cell_code(
            "display(Markdown('## 8. Recent-Distribution Results (Plasticity)'))\n"
            "if not comparison.empty:\n"
            "    recent_cols = [c for c in comparison.columns if 'recent' in c or c.startswith('delta_recent') or c in ['eval_id','train_end_global_index','holdout_prevalence']]\n"
            "    fmt_table(comparison[recent_cols].round(4).head(15), 'Recent holdout metrics (sample)')\n"
            "    if (FIGURES_DIR / 'recent_holdout_f1.png').exists():\n"
            "        display(Image(filename=str(FIGURES_DIR / 'recent_holdout_f1.png')))\n"
            "    if (FIGURES_DIR / 'delta_recent_f1.png').exists():\n"
            "        display(Image(filename=str(FIGURES_DIR / 'delta_recent_f1.png')))"
        ),
        _cell_code(
            "display(Markdown('## 9. Historical-Distribution Results (Stability)'))\n"
            "if not comparison.empty:\n"
            "    hist_cols = [c for c in comparison.columns if 'historical' in c or c.startswith('delta_historical') or c in ['eval_id','train_end_global_index']]\n"
            "    fmt_table(comparison[hist_cols].round(4).head(15), 'Historical validation metrics (sample)')\n"
            "    if (FIGURES_DIR / 'historical_f1.png').exists():\n"
            "        display(Image(filename=str(FIGURES_DIR / 'historical_f1.png')))\n"
            "    if (FIGURES_DIR / 'delta_historical_f1.png').exists():\n"
            "        display(Image(filename=str(FIGURES_DIR / 'delta_historical_f1.png')))"
        ),
        _cell_code(
            "display(Markdown('## 10. Stability–Plasticity Analysis'))\n"
            "if not comparison.empty and 'delta_recent_f1' in comparison.columns:\n"
            "    stats = pd.DataFrame([{\n"
            "        'mean_delta_recent_f1': comparison['delta_recent_f1'].mean(),\n"
            "        'mean_delta_historical_f1': comparison['delta_historical_f1'].mean(),\n"
            "        'n_recent_pass': int((comparison['delta_recent_f1'] > 0).sum()),\n"
            "        'n_stability_pass': int(comparison['stability_pass'].sum()) if 'stability_pass' in comparison.columns else None,\n"
            "    }])\n"
            "    fmt_table(stats.round(6), 'Dual-distribution summary')\n"
            "    if (FIGURES_DIR / 'plasticity_vs_stability.png').exists():\n"
            "        display(Image(filename=str(FIGURES_DIR / 'plasticity_vs_stability.png')))"
        ),
        _cell_code(
            "display(Markdown('## 11. Promotion Decisions'))\n"
            "promo_table = pd.DataFrame([{\n"
            "    'evaluations': promo['n_evaluations'],\n"
            "    'valid': promo['n_valid_evaluations'],\n"
            "    'promotions': promo['n_promotions'],\n"
            "    'invalid_leakage': promo['n_invalid_leakage'],\n"
            "    'mean_delta_recent_f1': promo.get('mean_delta_recent_f1'),\n"
            "    'mean_delta_historical_f1': promo.get('mean_delta_historical_f1'),\n"
            "}])\n"
            "fmt_table(promo_table.round(6), 'Promotion statistics')\n"
            "if not promo_events.empty:\n"
            "    show = promo_events[['eval_id','tier','recent_pass','stability_pass','promoted','valid']].head(20)\n"
            "    fmt_table(show, 'Promotion events (sample)')\n"
            "if (FIGURES_DIR / 'promotion_timeline.png').exists():\n"
            "    display(Image(filename=str(FIGURES_DIR / 'promotion_timeline.png')))"
        ),
        _cell_code(
            "display(Markdown('## 12. Final Model-Version Path'))\n"
            "display(Markdown(f\"Promotions during E-dev: **{promo['n_promotions']}**\"))\n"
            "display(Markdown('Each promotion updates the deployed model via VersionManager after a valid DDAP gate.'))"
        ),
        _cell_md(
            "## 13. Limitations\n\n"
            "- Simulated Easy/Medium/Hard stream; not live traffic.\n"
            "- H=500 and δ=0.004945 pre-registered; no post-hoc tuning.\n"
            "- Recent holdout prevalence varies by tier position.\n"
            "- FE v2 remains compact; no rich native PhiUSIIL features."
        ),
        _cell_code(
            "delta = promo.get('stability_f1_tolerance', 0.004945)\n"
            "n_promo = promo['n_promotions']\n"
            "mean_dr = promo.get('mean_delta_recent_f1')\n"
            "zero_leak = promo.get('n_invalid_leakage', 0) == 0\n"
            "if n_promo > 0 and zero_leak:\n"
            "    verdict = 'SUPPORTED — legitimate DDAP promotion(s) under pre-registered rule'\n"
            "elif mean_dr is not None and mean_dr <= 0:\n"
            "    verdict = 'NOT SUPPORTED — candidates do not improve unseen recent F1 on average'\n"
            "else:\n"
            "    verdict = 'NOT SUPPORTED — no promotion under dual-distribution gate'\n"
            "display(Markdown('## 14. Conclusion'))\n"
            "display(Markdown(f\"**Verdict:** {verdict}\"))\n"
            "display(Markdown(\n"
            "    f\"Experiment E-dev tested plasticity (recent holdout H={promo.get('recent_holdout_size')}) \"\n"
            "    f\"against stability (historical F1 within δ={delta:.6f}). \"\n"
            "    \"Negative outcomes are reported without threshold relaxation.\"\n"
            "))"
        ),
    ]

    setup = NOTEBOOK_SOURCE.replace("__PROJECT_ROOT__", str(PROJECT_ROOT).replace("\\", "/"))
    all_cells = [_cell_code(setup)] + cells
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": all_cells,
    }


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("Wrote", NOTEBOOK_PATH)

    if "--execute" in sys.argv:
        import subprocess

        venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
        python = str(venv_python if venv_python.exists() else sys.executable)
        cmd = [
            python,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            str(NOTEBOOK_PATH),
        ]
        print("Executing notebook...")
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
        print("Executed notebook with embedded outputs.")


if __name__ == "__main__":
    main()
