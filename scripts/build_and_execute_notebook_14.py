#!/usr/bin/env python3
"""Generate and execute Notebook 14 — post-experiment mixed-distribution evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "14_final_model_evaluation.ipynb"
REPORT_DIR = PROJECT_ROOT / "reports" / "final_model_evaluation"
DATA_DIR = PROJECT_ROOT / "data" / "final_evaluation"
FIG_DIR = REPORT_DIR / "figures"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "source": [text], "outputs": [], "execution_count": None}


def build_notebook() -> dict:
    root = str(PROJECT_ROOT).replace("\\", "/")
    cells = [
        _md(
            "# Notebook 14 — Post-Experiment Mixed-Distribution Model Evaluation\n\n"
            "Loads **persisted artefacts only**. Does not retrain, recover G, or re-fetch DeepURLBench."
        ),
        _md("## SECTION 1 — Research question\n\nHow do endpoint models perform across historical, forward-temporal recent, and controlled mixed distributions? **This is not Experiment G.**"),
        _md("## SECTION 2 — Why Recent F1 is not overall performance\n\nRolling Recent F1 during F/G measures in-stream holdouts. This notebook uses a **new January 2023** period and a **50:50 distribution-balanced** mixed test."),
        _code(
            f'''from pathlib import Path
import json
import pandas as pd
from IPython.display import Markdown, display, Image

PROJECT_ROOT = Path(r"{root}")
REPORT_DIR = PROJECT_ROOT / "reports/final_model_evaluation"
DATA_DIR = PROJECT_ROOT / "data/final_evaluation"
FIG_DIR = REPORT_DIR / "figures"
'''
        ),
        _md("## SECTION 3–7 — Dataset provenance, audits, mixed construction"),
        _code("meta = json.load(open(DATA_DIR / 'final_test_metadata.json')); meta.keys()"),
        _code("display(Markdown(open(REPORT_DIR / 'dataset_audit.md').read()))"),
        _code("freeze = json.load(open(REPORT_DIR / 'test_freeze_manifest.json')); pd.Series(freeze)"),
        _md("## SECTION 8 — Model provenance"),
        _code("display(Markdown(open(REPORT_DIR / 'preregistration.md').read()))"),
        _md("## SECTION 9 — G artefact recovery"),
        _code(
            """recovery_path = REPORT_DIR / 'models/recovery_manifest.json'
if recovery_path.exists():
    recovery = json.load(open(recovery_path))
    display(Markdown(f\"**G recovery:** {recovery.get('status')}\"))
    pd.Series({k: recovery[k] for k in ['expected_recent','recovered_recent','expected_historical_f1','recovered_historical_f1'] if k in recovery})
else:
    display(Markdown('G recovery manifest not found — evaluation used v1.0 and F only.'))"""
        ),
        _md("## SECTION 10 — Historical_Final results"),
        _code("hist = pd.read_csv(REPORT_DIR / 'historical_metrics.csv'); hist"),
        _md("## SECTION 11 — Recent_Final results"),
        _code("recent = pd.read_csv(REPORT_DIR / 'recent_metrics.csv'); recent"),
        _md("## SECTION 12 — Mixed_Final results"),
        _code("mixed = pd.read_csv(REPORT_DIR / 'mixed_metrics.csv'); mixed"),
        _md("## SECTION 13 — Precision/recall / error decomposition"),
        _code("pd.read_csv(REPORT_DIR / 'confusion_matrices.csv')"),
        _code("pd.read_csv(REPORT_DIR / 'paired_comparisons.csv')"),
        _md("## SECTION 14 — Paired bootstrap"),
        _code("bootstrap = json.load(open(REPORT_DIR / 'bootstrap_results.json')); pd.DataFrame(bootstrap).T"),
        _md("## SECTION 15 — Seen vs unseen FE vectors (Recent)"),
        _code("pd.read_csv(REPORT_DIR / 'recent_fe_familiarity_metrics.csv')"),
        _md("## SECTION 16–17 — Stability–plasticity & absolute vs relative performance"),
        _code(
            """metrics = pd.read_csv(REPORT_DIR / 'model_metrics.csv')
pivot = metrics.pivot(index='model', columns='world', values='f1')
display(Markdown('### Three-world F1 matrix'))
pivot"""
        ),
        _code(
            """recent_f1 = pivot['recent']
display(Markdown(
    '**Relative:** compare deltas vs v1.0. '
    '**Absolute:** low recent F1 may persist even when adaptation improves over baseline.'
))
recent_f1.to_frame('Recent_F1')"""
        ),
        _md("## SECTION 18 — Limitations\n\n- Historical test.csv previously used for v1.0 in NB08\n- January 2023 is same source family as F/G but chronologically untouched\n- 50:50 mixture is artificial\n- G model reconstructed, not originally persisted"),
        _md("## SECTION 19 — Final endpoint comparison"),
        _code("display(Markdown(open(REPORT_DIR / 'experiment_summary.md').read()))"),
        _md("## SECTION 20 — Relationship to Experiment G\n\nExperiment G tests replay within the Dec 2022 stream. This notebook tests **endpoint models** on **new** temporal and mixed populations. **Does not change Experiment G verdict.**"),
        _md("## SECTION 21 — Figures"),
        _code("""for p in sorted(FIG_DIR.glob('*.png')):
    display(Markdown(f'### {p.name}'))
    display(Image(filename=str(p)))"""),
        _md("## Final conclusion\n\nSee experiment_summary.md for descriptive endpoint ranking. No new experiment hypothesis verdict is assigned."),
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
    if not (REPORT_DIR / "model_metrics.csv").exists():
        raise SystemExit(
            "Run scripts/run_final_model_evaluation.py first to generate artefacts."
        )
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")
    execute_notebook(NOTEBOOK_PATH)
    print(f"Executed {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
