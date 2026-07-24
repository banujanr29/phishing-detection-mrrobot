"""Build and execute Notebook 10 — Experiment D-dev analysis.

Loads persisted artefacts from ``reports/experiment_d/dev/``.
Does NOT rerun the experiment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "10_experiment_d_recent_window_retraining.ipynb"
REPORT_DIR = PROJECT_ROOT / "reports" / "experiment_d" / "dev"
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
REPORT_DIR = PROJECT_ROOT / "reports" / "experiment_d" / "dev"
FIGURES_DIR = REPORT_DIR / "figures"
EXP_A_DIR = PROJECT_ROOT / "reports" / "nb09"

assert REPORT_DIR.exists(), f"Missing artefacts: {REPORT_DIR}"
assert (REPORT_DIR / "experiment_summary.json").exists()

with (REPORT_DIR / "configuration.json").open(encoding="utf-8") as f:
    config = json.load(f)
with (REPORT_DIR / "experiment_summary.json").open(encoding="utf-8") as f:
    summary = json.load(f)
with (REPORT_DIR / "promotion_statistics.json").open(encoding="utf-8") as f:
    promo = json.load(f)
with (REPORT_DIR / "runtime_statistics.json").open(encoding="utf-8") as f:
    runtime = json.load(f)

rwr_df = pd.read_csv(REPORT_DIR / "rwr_window_composition.csv")
cand_df = pd.read_csv(REPORT_DIR / "candidate_metrics.csv")
matched_a = pd.read_csv(REPORT_DIR / "matched_experiment_a_comparison.csv")
regime_df = pd.read_csv(REPORT_DIR / "regime_metrics.csv")
retrain_df = pd.read_csv(REPORT_DIR / "retraining_events.csv")
cycles_df = pd.read_csv(REPORT_DIR / "cycles_all.csv") if (REPORT_DIR / "cycles_all.csv").exists() else pd.DataFrame()

pd.set_option("display.max_rows", 30)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

def fmt_table(df: pd.DataFrame, title: str) -> None:
    display(Markdown(f"**{title}**"))
    display(df)

display(Markdown("# Notebook 10 — Experiment D: Recent-Window Retraining (D-dev)"))
display(Markdown(
    "This notebook **loads persisted D-dev artefacts** only. "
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
            "## 1. Research Motivation\n\n"
            "Experiment A (NB09) accumulated **all** verified adaptive observations into the candidate "
            "retraining corpus (`original_train ∪ entire_adaptive_history`). Root-cause analysis showed "
            "that during **Hard** retrains, Hard rows remained a **minority** in the adaptive bag while "
            "Easy and Medium dominated — diluting current-regime signal.\n\n"
            "**RWR hypothesis:** Using only the **most recent W** adaptive samples for candidate training "
            "should increase the influence of the current regime without discarding cumulative storage."
        ),
        _cell_md(
            "## 2. Research Question\n\n"
            "> Does replacing cumulative adaptive history with a recent adaptive window improve candidate "
            "adaptation while retaining the frozen supervised model and promotion protocol?"
        ),
        _cell_md(
            "## 3. Experimental Hypothesis\n\n"
            "- **H0:** Recent-window retraining does not improve candidate quality relative to Experiment A.\n"
            "- **H1:** Recent-window retraining improves candidate quality and/or current-regime adaptation "
            "relative to Experiment A."
        ),
        _cell_code(
            "frozen = pd.DataFrame([\n"
            "    ['FE', config['feature_engineering_contract']],\n"
            "    ['Features', '18 (MODEL_FEATURE_COLUMNS)'],\n"
            "    ['Model', config['model_family']],\n"
            "    ['Promotion', 'candidate validation F1 > deployed validation F1'],\n"
            "    ['Drift', config['drift_rule']],\n"
            "    ['RWR window W', config['rwr_window_size']],\n"
            "    ['PPAW', 'Disabled' if not config['ppaw_enabled'] else 'Enabled'],\n"
            "    ['MAGG', 'Disabled' if not config['magg_enabled'] else 'Enabled'],\n"
            "    ['Stream', ' → '.join(config['stream_order'])],\n"
            "    ['Samples', f\"{config['samples_per_tier']:,} per tier ({config['total_stream_samples']:,} total)\"],\n"
            "], columns=['Component', 'Value'])\n"
            "fmt_table(frozen, '4. Frozen Experimental Components')"
        ),
        _cell_code(
            "protocol_cmp = pd.DataFrame([\n"
            "    ['Experiment A', 'original_train ∪ ALL adaptive history'],\n"
            "    ['Experiment D', f\"original_train ∪ LAST {config['rwr_window_size']:,} adaptive samples\"],\n"
            "], columns=['Protocol', 'Candidate training corpus'])\n"
            "fmt_table(protocol_cmp, '5. Experiment A vs Experiment D (single causal intervention)')"
        ),
        _cell_code(
            "ctx_rows = []\n"
            "for tier, ctx in summary.get('contexts', {}).items():\n"
            "    row = {'tier': tier, **{k: v for k, v in ctx.items() if k != 'tier'}}\n"
            "    ctx_rows.append(row)\n"
            "stream_comp = pd.DataFrame(ctx_rows)\n"
            "fmt_table(stream_comp.round(4) if not stream_comp.empty else stream_comp, '6. Stream composition')"
        ),
        _cell_md("## 7. RWR Window Evolution\n\nFigure 1–2: tier composition inside the 10k RWR window across retrain events."),
        _cell_code(
            "if not rwr_df.empty:\n"
            "    fig, ax = plt.subplots(figsize=(10, 5))\n"
            "    x = rwr_df['global_stream_row']\n"
            "    ax.stackplot(x, rwr_df['rwr_easy_rows'], rwr_df['rwr_medium_rows'], rwr_df['rwr_hard_rows'],\n"
            "                 labels=['Easy', 'Medium', 'Hard'], colors=['#90CAF9', '#FFB74D', '#E57373'], alpha=0.85)\n"
            "    ax.set_title('RWR Training Window Composition (row counts)', fontweight='bold')\n"
            "    ax.set_xlabel('Global stream row at retrain')\n"
            "    ax.set_ylabel('Rows in RWR window')\n"
            "    ax.legend(loc='upper left')\n"
            "    ax.grid(axis='y', alpha=0.3)\n"
            "    fig.tight_layout()\n"
            "    plt.show()\n"
            "    fig, ax = plt.subplots(figsize=(10, 5))\n"
            "    ax.plot(x, rwr_df['rwr_easy_pct']*100, label='Easy %', color='#1565C0')\n"
            "    ax.plot(x, rwr_df['rwr_medium_pct']*100, label='Medium %', color='#EF6C00')\n"
            "    ax.plot(x, rwr_df['rwr_hard_pct']*100, label='Hard %', color='#C62828')\n"
            "    ax.set_title('RWR Window Tier Composition (%)', fontweight='bold')\n"
            "    ax.set_xlabel('Global stream row at retrain')\n"
            "    ax.set_ylabel('Percentage of RWR window')\n"
            "    ax.set_ylim(0, 100)\n"
            "    ax.legend()\n"
            "    ax.grid(alpha=0.3)\n"
            "    fig.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('No RWR composition rows yet.')"
        ),
        _cell_code(
            "if not rwr_df.empty:\n"
            "    corpus = rwr_df[['global_stream_row','original_train_rows','rwr_used_count','rwr_hard_rows','hard_pct_of_rwr','hard_pct_of_combined']].copy()\n"
            "    corpus.columns = ['global_row','original_rows','rwr_rows','hard_in_rwr','hard_pct_rwr','hard_pct_combined']\n"
            "    fmt_table(corpus.round(4).head(15), '8. Training corpus composition (first 15 retrains)')\n"
            "    fmt_table(corpus.round(4).tail(15), '8. Training corpus composition (last 15 retrains)')"
        ),
        _cell_code(
            "act = summary['activity']\n"
            "tier_act = []\n"
            "if not cycles_df.empty:\n"
            "    for tier in ['easy','medium','hard']:\n"
            "        sub = cycles_df.loc[cycles_df['tier']==tier]\n"
            "        tier_act.append({\n"
            "            'tier': tier,\n"
            "            'cycles': len(sub),\n"
            "            'drift_positive': int(sub['drift_detected'].astype(bool).sum()),\n"
            "            'retrains': int(sub['retraining_triggered'].astype(bool).sum()),\n"
            "            'promotions': int(sub['candidate_promoted'].astype(bool).sum()),\n"
            "            'rejections': int(sub['candidate_rejected'].astype(bool).sum()),\n"
            "        })\n"
            "    tier_act_df = pd.DataFrame(tier_act)\n"
            "    fmt_table(tier_act_df, '9. Drift and retraining activity by tier')\n"
            "overall = pd.DataFrame([act])\n"
            "fmt_table(overall, '9. Overall activity')\n"
            "if (FIGURES_DIR / 'retrains_by_tier.png').exists():\n"
            "    display(Image(filename=str(FIGURES_DIR / 'retrains_by_tier.png')))"
        ),
        _cell_code(
            "if not cand_df.empty:\n"
            "    cols = ['tier','global_stream_row','candidate_f1','deployed_f1','delta_f1','candidate_precision','candidate_recall','candidate_pr_auc','candidate_roc_auc']\n"
            "    show = cand_df[[c for c in cols if c in cand_df.columns]].round(4)\n"
            "    fmt_table(show.head(20), '10. Candidate validation performance (sample)')\n"
            "    fig, ax = plt.subplots(figsize=(10,5))\n"
            "    ax.plot(cand_df['global_stream_row'], cand_df['candidate_f1'], 'o-', label='Candidate F1', color='#2E7D32')\n"
            "    ax.axhline(cand_df['deployed_f1'].iloc[0], color='#1565C0', ls='--', label='Deployed F1 ref')\n"
            "    ax.set_title('Candidate Validation F1 Across Retrains', fontweight='bold')\n"
            "    ax.set_xlabel('Global stream row')\n"
            "    ax.set_ylabel('F1')\n"
            "    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); plt.show()"
        ),
        _cell_code(
            "if not cand_df.empty:\n"
            "    margin_stats = {\n"
            "        'mean': cand_df['rejection_margin'].mean(),\n"
            "        'median': cand_df['rejection_margin'].median(),\n"
            "        'min': cand_df['rejection_margin'].min(),\n"
            "        'max': cand_df['rejection_margin'].max(),\n"
            "        'std': cand_df['rejection_margin'].std(),\n"
            "    }\n"
            "    display(Markdown('## 11. Rejection margin = candidate F1 − deployed F1 (promotion boundary = 0)'))\n"
            "    display(pd.DataFrame([margin_stats]).round(4))\n"
            "    if not matched_a.empty:\n"
            "        display(Markdown(f\"Experiment A historical mean rejection margin ≈ **-0.0069**; D-dev mean = **{cand_df['rejection_margin'].mean():.4f}**\"))\n"
            "    fig, ax = plt.subplots(figsize=(10,5))\n"
            "    ax.axhline(0, color='black', lw=1)\n"
            "    ax.plot(cand_df['global_stream_row'], cand_df['rejection_margin'], 'o-', color='#6A1B9A')\n"
            "    ax.set_title('Rejection Margin Across Retrains', fontweight='bold')\n"
            "    ax.set_xlabel('Global stream row'); ax.set_ylabel('ΔF1'); ax.grid(alpha=0.3)\n"
            "    fig.tight_layout(); plt.show()"
        ),
        _cell_code(
            "if not matched_a.empty:\n"
            "    paired = matched_a.round(4)\n"
            "    fmt_table(paired, '12. Paired Experiment A vs D comparison')\n"
            "    fig, ax = plt.subplots(figsize=(10,5))\n"
            "    colors = np.where(paired['d_minus_a_candidate_f1']>=0, '#2E7D32', '#C62828')\n"
            "    ax.bar(paired['global_stream_row'].astype(str), paired['d_minus_a_candidate_f1'], color=colors)\n"
            "    ax.axhline(0, color='black', lw=1)\n"
            "    ax.set_title('D − A Candidate F1 (paired retrains)', fontweight='bold')\n"
            "    ax.set_xlabel('Global stream row'); ax.set_ylabel('ΔF1 (D − A)')\n"
            "    plt.xticks(rotation=45, ha='right'); fig.tight_layout(); plt.show()\n"
            "    print('Mean paired D−A F1:', paired['d_minus_a_candidate_f1'].mean())\n"
            "else:\n"
            "    print('No paired A comparisons available.')"
        ),
        _cell_code(
            "display(Markdown('## 13. Current-regime performance (secondary diagnostic — does NOT control promotion)'))\n"
            "display(Markdown('Regime set: current-tier rows `[max(0, i−499), i]` inclusive; no future labels.'))\n"
            "if not regime_df.empty:\n"
            "    hard = regime_df.loc[regime_df['tier']=='hard'].copy()\n"
            "    if not hard.empty:\n"
            "        # Flatten nested dict columns if stored as strings\n"
            "        fmt_table(hard[['global_stream_row','row_in_tier','delta_f1','delta_recall','delta_precision','prevalence']].round(4), 'Hard-regime diagnostics')\n"
            "        if (FIGURES_DIR / 'hard_regime_delta_f1.png').exists():\n"
            "            display(Image(filename=str(FIGURES_DIR / 'hard_regime_delta_f1.png')))"
        ),
        _cell_code(
            "display(Markdown('## 14. Promotion analysis'))\n"
            "promo_table = pd.DataFrame([{\n"
            "    'candidates': promo['n_candidates'],\n"
            "    'retrains': promo['n_retrains'],\n"
            "    'promotions': promo['n_promotions'],\n"
            "    'rejections': promo['n_rejections'],\n"
            "    'promotion_rule': promo['promotion_rule'],\n"
            "}])\n"
            "display(promo_table)\n"
            "if promo['n_promotions']==0:\n"
            "    display(Markdown('No promotions occurred. This reflects the frozen validation gate, not an implementation failure.'))\n"
            "    if not cand_df.empty:\n"
            "        display(cand_df['rejection_margin'].describe().to_frame('rejection_margin'))"
        ),
        _cell_code(
            "mean_d_a = summary['matched_exp_a'].get('mean_d_minus_a_candidate_f1')\n"
            "mean_margin = promo.get('mean_delta_f1')\n"
            "hard_delta = regime_df.loc[regime_df['tier']=='hard','delta_f1'].mean() if not regime_df.empty else None\n"
            "EXP_A_MARGIN = -0.0069\n"
            "evidence = []\n"
            "if promo['n_promotions'] > 0:\n"
            "    evidence.append('promotion occurred')\n"
            "if mean_margin is not None and mean_margin > EXP_A_MARGIN:\n"
            "    evidence.append(f'rejection margin improved vs Exp A ({mean_margin:.4f} > {EXP_A_MARGIN})')\n"
            "if mean_d_a is not None and abs(mean_d_a) > 1e-4 and mean_d_a > 0:\n"
            "    evidence.append(f'paired D−A candidate F1 materially positive ({mean_d_a:.6f})')\n"
            "if hard_delta is not None and hard_delta > 0:\n"
            "    evidence.append(f'Hard regime diagnostic ΔF1 positive ({hard_delta:.4f})')\n"
            "if promo['n_promotions'] > 0 and mean_d_a is not None and mean_d_a > 1e-4:\n"
            "    verdict = 'SUPPORTED'\n"
            "elif evidence:\n"
            "    verdict = 'PARTIALLY SUPPORTED'\n"
            "else:\n"
            "    verdict = 'NOT SUPPORTED'\n"
            "display(Markdown('## 15. Hypothesis evaluation'))\n"
            "display(Markdown(f\"**Verdict:** {verdict}\"))\n"
            "display(Markdown('Evidence: ' + ('; '.join(evidence) if evidence else 'none of pre-registered success criteria met')))"
        ),
        _cell_md(
            "## 16. Scientific Interpretation\n\n"
            "**Evidence:** Tables and figures above quantify RWR window shift, candidate validation metrics, "
            "and paired comparisons with Experiment A.\n\n"
            "**Inference:** If Hard share in the RWR window rises during Hard streaming while cumulative "
            "Experiment A would retain Easy/Medium mass, RWR addresses **dilution**. Trade-off: shorter "
            "memory may improve **plasticity** but reduce stability from long historical adaptive signal.\n\n"
            "**Hypothesis:** Judged against pre-registered criteria in Section 15."
        ),
        _cell_md(
            "## 17. Limitations\n\n"
            "- PhiUSIIL stream is a **simulated** external sequence (Easy/Medium/Hard regimes).\n"
            "- W = 10,000 is a pre-registered design choice; sensitivity not explored here.\n"
            "- FE v2 remains compact; feature redundancy predates adaptation.\n"
            "- Static validation remains the **authoritative promotion distribution**.\n"
            "- Real traffic would be heterogeneous and non-stationary in ways this design does not capture."
        ),
        _cell_code(
            "proceed = (\n"
            "    promo['n_promotions'] > 0\n"
            "    or (mean_margin is not None and mean_margin > EXP_A_MARGIN + 0.001)\n"
            "    or (mean_d_a is not None and mean_d_a > 0.001)\n"
            ")\n"
            "final = 'PROCEED TO FULL EXPERIMENT D' if proceed else 'DO NOT PROCEED TO FULL EXPERIMENT D'\n"
            "display(Markdown('## 18. Final Verdict'))\n"
            "display(Markdown(f\"### {final}\"))\n"
            "display(Markdown(\n"
            "    'Decision based on pre-registered D-dev criteria: paired candidate F1 improvement, '\n"
            "    'rejection-margin movement toward promotion boundary, and Hard-regime diagnostics.'\n"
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
