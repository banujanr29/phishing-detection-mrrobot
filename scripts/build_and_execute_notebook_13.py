"""Generate and execute Notebook 13 (Experiment G dev + full confirmatory)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "13_experiment_g_replay_memory.ipynb"
DEV_DIR = PROJECT_ROOT / "reports" / "experiment_g" / "dev"
FULL_DIR = PROJECT_ROOT / "reports" / "experiment_g" / "full"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "source": [text], "outputs": [], "execution_count": None}


def build_notebook() -> dict:
    root = str(PROJECT_ROOT).replace("\\", "/")
    cells = [
        _md("# Notebook 13 — Experiment G: Bounded Replay Memory\n\nComplete research record: G-dev (exploratory) + Full G (confirmatory). Loads persisted artefacts only."),
        _code(
            f'''from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from IPython.display import Markdown, display, Image

PROJECT_ROOT = Path(r"{root}")
DEV_DIR = PROJECT_ROOT / "reports/experiment_g/dev"
FULL_DIR = PROJECT_ROOT / "reports/experiment_g/full"
FIG_DEV = DEV_DIR / "figures"
FIG_FULL = FULL_DIR / "figures"

def _load(report_dir):
    with open(report_dir / "configuration.json", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(report_dir / "analysis_summary.json", encoding="utf-8") as f:
        analysis = json.load(f)
    matched = pd.read_csv(report_dir / "matched_f_vs_g.csv")
    leakage = pd.read_csv(report_dir / "leakage_audit.csv")
    return cfg, analysis, matched, leakage

dev_cfg, dev_a, dev_m, dev_l = _load(DEV_DIR)
full_cfg, full_a, full_m, full_l = _load(FULL_DIR)
dev_vs_full = pd.read_csv(FULL_DIR / "dev_vs_full_comparison.csv")
print("G-dev verdict:", dev_a.get("verdict_classification"))
print("Full G verdict:", full_a.get("replay_hypothesis_verdict"))
print("Replication:", full_a.get("dev_full_replication"))
print("Architecture:", full_a.get("architecture_verdict"))
'''
        ),
        _md("## PART I–II — Motivation & G Design\n\nExperiment F: `T=F = O ∪ R_t`. Experiment G: `T=G = O ∪ R_t ∪ M_t` with SCR replay M=5000."),
        _md("## PART III–IV — G-dev Results & Decision"),
        _code("display(Markdown(f'G-dev primary Δ: **{dev_a[\"primary_endpoint\"][\"mean\"]:.4f}** CI [{dev_a[\"primary_endpoint\"][\"bootstrap_ci_low\"]:.4f}, {dev_a[\"primary_endpoint\"][\"bootstrap_ci_high\"]:.4f}]\\nDecision: **{dev_a.get(\"full_g_decision\")}**'))"),
        _md("## PART V — Full G Configuration"),
        _code("display(Markdown(f'Frozen: W={full_cfg[\"rwr_window_size\"]}, M={full_cfg[\"replay_memory_size\"]}, seed={full_cfg[\"replay_seed\"]}, rows={full_cfg.get(\"g_dev_max_rows\",50241)}'))"),
        _md("## PART VI — Full G Leakage Audit"),
        _code("assert full_l['overlap_count'].max()==0; print('Full G leakage: PASS')"),
        _md("## PART VII — Full F vs G Results"),
        _code("full_m[['train_end_global_index','f_candidate_recent_f1','g_candidate_recent_f1','paired_delta_recent_f1']].tail(8)"),
        _code("display(Markdown(f\"Primary: mean Δ={full_a['primary_endpoint']['mean']:.4f}, CI=[{full_a['primary_endpoint']['bootstrap_ci_low']:.4f},{full_a['primary_endpoint']['bootstrap_ci_high']:.4f}]\"))"),
        _md("## PART VIII — Replay Memory Coverage"),
        _code("pd.read_csv(FULL_DIR/'replay_vector_coverage.csv')[['train_end_global_index','replay_old_vector_coverage','replay_novel_vector_fraction']].tail(8)"),
        _md("## PART IX — C1–C4 Mechanism"),
        _code("pd.read_csv(FULL_DIR/'category_metrics.csv').groupby('memory_category').agg({'row_count':'sum','delta_f1':'mean'})"),
        _md("## PART X — Historical Stability"),
        _code("pd.read_csv(FULL_DIR/'historical_metrics.csv').tail(5)"),
        _md("## PART XI — Promotion Behaviour"),
        _code("json.load(open(FULL_DIR/'promotion_statistics.json'))"),
        _md("## PART XII — Dev vs Full Replication"),
        _code("dev_vs_full"),
        _md("## PART XIII–XV — Limitations, Verdict, URL Pipeline Conclusion"),
        _code("display(Markdown(f\"**Replay hypothesis:** {full_a.get('replay_hypothesis_verdict')}\\n\\n**Architecture:** {full_a.get('architecture_verdict')}\\n\\n**Replication:** {full_a.get('dev_full_replication')}\"))"),
        _md("## Figures — Full G"),
        _code("for p in sorted(FIG_FULL.glob('*.png')): display(Image(filename=str(p)))"),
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
    if not FULL_DIR.exists():
        raise SystemExit(f"Full G artefacts missing: {FULL_DIR}. Run: python scripts/run_experiment_g.py --full")
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")
    execute_notebook(NOTEBOOK_PATH)
    print(f"Executed {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
