"""Generate and execute Notebook 12 (Experiment F viva artefact)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "12_experiment_f_external_ddap_validation.ipynb"
REPORT_DIR = PROJECT_ROOT / "reports" / "experiment_f"
FROZEN_META = PROJECT_ROOT / "data" / "external" / "deepurlbench" / "deepurlbench_external_frozen_metadata.json"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "source": [text], "outputs": [], "execution_count": None}


def build_notebook() -> dict:
    cells = [
        _md("# Notebook 12 — Experiment F: External Temporal Validation of DDAP\n\n**External validation** of the frozen DDAP policy on DeepURLBench. This notebook loads persisted artefacts only — no model retraining."),
        _code(
            '''from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display, Image

PROJECT_ROOT = Path(r"C:/Users/banuj/Downloads/phishing-detection")
REPORT_DIR = PROJECT_ROOT / "reports" / "experiment_f"
FIGURES_DIR = REPORT_DIR / "figures"
FROZEN_META = PROJECT_ROOT / "data/external/deepurlbench/deepurlbench_external_frozen_metadata.json"

assert REPORT_DIR.exists()
with open(REPORT_DIR / "configuration.json", encoding="utf-8") as f:
    config = json.load(f)
with open(REPORT_DIR / "experiment_summary.json", encoding="utf-8") as f:
    summary = json.load(f)
with open(REPORT_DIR / "analysis_summary.json", encoding="utf-8") as f:
    analysis = json.load(f)
with open(FROZEN_META, encoding="utf-8") as f:
    frozen = json.load(f)
prereg = (REPORT_DIR / "preregistration.md").read_text(encoding="utf-8")
comparison = pd.read_csv(REPORT_DIR / "dual_distribution_comparison.csv")
leakage = pd.read_csv(REPORT_DIR / "leakage_audit.csv")
historical = pd.read_csv(REPORT_DIR / "historical_metrics.csv")
recent = pd.read_csv(REPORT_DIR / "recent_metrics.csv")
cycles = pd.read_csv(REPORT_DIR / "cycles/cycles_all.csv")
hist_stab = pd.read_csv(REPORT_DIR / "historical_stability.csv")
uncertainty = pd.read_csv(REPORT_DIR / "statistical_uncertainty.csv") if (REPORT_DIR / "statistical_uncertainty.csv").exists() else pd.DataFrame()
persistence = pd.read_csv(REPORT_DIR / "persistence_analysis.csv") if (REPORT_DIR / "persistence_analysis.csv").exists() else pd.DataFrame()
fe_seen = pd.read_csv(REPORT_DIR / "fe_seen_unseen_analysis.csv") if (REPORT_DIR / "fe_seen_unseen_analysis.csv").exists() else pd.DataFrame()
phiusiil = pd.read_csv(REPORT_DIR / "phiusiil_overlap_sensitivity.csv") if (REPORT_DIR / "phiusiil_overlap_sensitivity.csv").exists() else pd.DataFrame()
print("Report:", REPORT_DIR)
print("Verdict:", analysis.get("verdict_classification"))
'''
        ),
        _md("## 1–2. Motivation & Why External Validation\n\nDDAP was developed on PhiUSIIL (Experiment E). Experiment F tests whether the **frozen** policy transfers to an independent chronological stream without retuning."),
        _md("## 3–4. DeepURLBench Provenance & Audit\n\nSource: [DeepInstinct/DeepURLBench](https://huggingface.co/datasets/DeepInstinct/DeepURLBench). Two-day slice (2022-12-01 → 2022-12-02)."),
        _code("display(Markdown(f'''\\n- Pre-clean rows: **{frozen['pre_clean_rows']:,}**\\n- Final rows: **{frozen['final_rows']:,}**\\n- Benign / phishing: **{frozen['benign_count']:,}** / **{frozen['phishing_count']:,}**\\n- Prevalence: **{frozen['prevalence']:.2%}**\\n- FE v2 unseen vectors: **{frozen['fe_v2_audit_summary']['fraction_vectors_unseen_in_train']:.1%}**\\n- Cross-dataset FE label conflicts (not removed): **{frozen['fe_v2_audit_summary']['cross_dataset_fe_v2_label_conflicts']}**\\n'''))"),
        _md("## 5–6. Leakage Policy & Frozen Stream Hash\n\nRemoved rows overlapping internal train/val/test by **raw URL OR normalize_url()**. PhiUSIIL and FE-vector collisions retained."),
        _code("display(Markdown(f\"SHA-256: `{frozen['parquet_sha256']}`\\n\\nRemoved overlap rows: **{frozen['unique_rows_removed']}** (post-clean internal overlap = **0**).\"))"),
        _md("## 7–9. Pre-registration & Frozen DDAP Parameters"),
        _code("display(Markdown(prereg[:2000] + ('...' if len(prereg)>2000 else '')))"),
        _code("display(Markdown(f\"\\n| Parameter | Value |\\n|---|---|\\n| W | {config['rwr_window_size']} |\\n| H | {config['recent_holdout_size']} |\\n| δ | {config['stability_f1_tolerance']} |\\n| Threshold | {config['decision_threshold']} |\\n| PPAW | OFF |\\n| Starting model | {config['starting_deployed_version']} |\"))"),
        _md("## 10. Temporal Protocol\n\nPast verified observations → latest W=10,000 → train candidate → evaluate on next H=500 unseen holdout → holdout becomes training-eligible only after evaluation."),
        _md("## 11. Leakage Audit"),
        _code("leakage.head(10) if not leakage.empty else 'No evaluations'"),
        _code("assert leakage['overlap_count'].max() == 0 if not leakage.empty else True\nprint('All evaluations: overlap_count = 0')"),
        _md("## 12. Chronological Prevalence"),
        _code("if (FIGURES_DIR / 'prevalence_over_blocks.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'prevalence_over_blocks.png')))"),
        _md("## 13. Drift Behaviour"),
        _code("print('Drift-positive cycles:', int(cycles['drift_detected'].sum()), '/', len(cycles))\nif (FIGURES_DIR / 'drift_events.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'drift_events.png')))"),
        _md("## 14–15. Recent & Historical Performance"),
        _code("if (FIGURES_DIR / 'recent_holdout_f1.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'recent_holdout_f1.png')))\nif (FIGURES_DIR / 'historical_f1.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'historical_f1.png')))"),
        _md("## 16. Promotions & Rejections"),
        _code("promoted = comparison[comparison['promoted']==True]\nrejected = comparison[comparison['promoted']==False]\nprint(f'Evaluations: {len(comparison)} | Promotions: {len(promoted)} | Rejections: {len(rejected)}')\npromoted[['train_end_global_index','delta_recent_f1','delta_historical_f1']].head(10)"),
        _md("## 17. Plasticity vs Stability"),
        _code("if (FIGURES_DIR / 'plasticity_vs_stability.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'plasticity_vs_stability.png')))"),
        _md("## 18. FP/FN Decomposition"),
        _code("if (FIGURES_DIR / 'promotion_fp_fn.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'promotion_fp_fn.png')))"),
        _md("## 19. Statistical Uncertainty (paired bootstrap, seed=42)"),
        _code("uncertainty.head(10) if not uncertainty.empty else 'No promoted evaluations'"),
        _md("## 20. Persistence Analysis"),
        _code("if not persistence.empty:\n    print('Persistence rows:', len(persistence))\n    print('Positive rate:', (persistence['delta_f1_promoted_vs_replaced']>0).mean())\nif (FIGURES_DIR / 'persistence.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'persistence.png')))"),
        _md("## 21. Model Version Timeline"),
        _code("if (FIGURES_DIR / 'promotion_timeline.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'promotion_timeline.png')))\nif (FIGURES_DIR / 'historical_f1_versions.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'historical_f1_versions.png')))"),
        _md("## 22. Sequential δ Accumulation"),
        _code("hist_stab.tail(10)\nprint('Sequential δ accumulation:', analysis.get('sequential_delta_accumulation'))\nprint('Max degradation from v1.0:', analysis.get('max_historical_degradation_from_v1_0'))"),
        _md("## 23. FE Seen vs Unseen"),
        _code("fe_seen if not fe_seen.empty else 'N/A'\nif (FIGURES_DIR / 'fe_seen_unseen.png').exists():\n    display(Image(filename=str(FIGURES_DIR / 'fe_seen_unseen.png')))"),
        _md("## 24. PhiUSIIL Overlap Sensitivity (post-hoc)"),
        _code("phiusiil if not phiusiil.empty else 'N/A'"),
        _md("## 25. Comparison with Experiment E"),
        _code("pd.DataFrame([analysis['experiment_e_comparison']['experiment_e'], analysis['experiment_e_comparison']['experiment_f']])"),
        _md("## 26. Limitations\n\n- External stream spans only 2 days; limited temporal breadth.\n- 71.8% FE v2 vectors unseen in original training.\n- 851 FE-vector label conflicts retained by design.\n- 321 PhiUSIIL normalized overlaps flagged but not removed.\n- Sequential δ gate compares to current deployed model, allowing cumulative drift from v1.0."),
        _md("## 27. Scientific Verdict"),
        _code(
            '''verdict = analysis.get("verdict_classification", "INCONCLUSIVE")
display(Markdown(f"## Verdict: **{verdict}**"))

display(Markdown("### SAFE TO CLAIM"))
for c in analysis.get("safe_to_claim", []):
    display(Markdown(f"- {c}"))

display(Markdown("### NOT SAFE TO CLAIM"))
for c in analysis.get("not_safe_to_claim", []):
    display(Markdown(f"- {c}"))

display(Markdown(f"""
### Summary metrics
- Final model: **{summary.get('final_model_version')}**
- Promotions: **{summary['activity']['n_promotions']}** / **{summary['activity']['n_ddap_evaluations']}** evaluations
- Mean ΔRecent F1: **{summary['promotion_statistics']['mean_delta_recent_f1']:.5f}**
- Leakage violations: **{analysis.get('leakage_violations', 0)}**
"""))
'''
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells,
    }


def execute_notebook(path: Path) -> None:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute()
    nbformat.write(nb, path)


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")
    execute_notebook(NOTEBOOK_PATH)
    print(f"Executed {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
