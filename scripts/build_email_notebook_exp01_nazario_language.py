"""Build notebooks/emails/experiments/exp01_nazario_language_validation.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "experiments" / "exp01_nazario_language_validation.ipynb"


def md(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip("\n") + "\n")


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip("\n") + "\n")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}

    cells: list[nbf.NotebookNode] = []

    cells.append(
        md(
            """
# EXP_EMAIL_01 — Nazario Language Validation

**Experiment type:** Methodological / research (not main pipeline)

| Field | Value |
|-------|-------|
| Experiment ID | `EXP_EMAIL_01` |
| Name | `NAZARIO_LANGUAGE_VALIDATION` |
| Location | `notebooks/emails/experiments/` |

## Research question

Can a validated language-identification procedure reliably distinguish
**English** from **confirmed non-English** email records well enough to assign
per-record English eligibility for Nazario?

This notebook produces **evidence only**. It does **not**:

- modify Notebook 02 or eligibility
- freeze Corpus v1
- train phishing models

## Prior audit context

Read before execution:

- `reports/email_preprocessing/language_provenance_audit.md`
- `reports/email_preprocessing/nazario_enron_ham_language_audit.md`

**Nazario:** `INSUFFICIENT` for blanket `SOURCE_LEVEL` English  
**Enron ham/spam:** out of scope for this experiment
"""
        )
    )

    cells.append(
        md(
            """
## 1. Environment & paths
"""
        )
    )

    cells.append(
        code(
            """
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src" / "email_pipeline").exists():
    for parent in Path.cwd().resolve().parents:
        if (parent / "src" / "email_pipeline").exists():
            PROJECT_ROOT = parent
            break

SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REPORT_DIR = PROJECT_ROOT / "reports/email_preprocessing/experiments/exp01_nazario_language"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("REPORT_DIR:", REPORT_DIR)
"""
        )
    )

    cells.append(
        md(
            """
## 2. Input verification (Phase 1)

Verify `Nazario.csv` and PhishFuzzer seed JSON against frozen Notebook 01
SHA-256 registry. **Stop** if hashes diverge.
"""
        )
    )

    cells.append(
        code(
            """
from email_pipeline.experiments.exp01_nazario_language import (
    DETECTOR_CANDIDATES,
    PREFERRED_DETECTOR,
    dependency_gate,
    verify_inputs,
)

input_verification = verify_inputs(PROJECT_ROOT)
print(json.dumps(input_verification, indent=2))

if input_verification["status"] == "stop":
    raise SystemExit("INPUT VERIFICATION FAILED — STOP")
"""
        )
    )

    cells.append(
        md(
            """
## 3. Language task definition (Phase 2)

Per-record eligibility decisions:

| Decision | Meaning |
|----------|---------|
| `ENGLISH` | Eligible for English Corpus v1 (subject to later human/policy approval) |
| `CONFIRMED_NON_ENGLISH` | Excluded from English Corpus v1 |
| `UNCERTAIN` | Manual review; never forced into English |

ASCII/Latin ratios are **not** classifiers — script checks are diagnostic only.
"""
        )
    )

    cells.append(
        md(
            """
## 4. Detector selection research (Phase 3)

Evaluate offline language-ID options before any install. Selection criteria:

- reproducibility & version pinning
- short-text / email noise behaviour
- confidence/probability for abstention
- offline / deterministic operation
- licensing and maintenance

**Policy:** no LLM/API classifiers; no internet classification APIs.
"""
        )
    )

    cells.append(
        code(
            """
detector_table = pd.DataFrame(DETECTOR_CANDIDATES)
display_cols = [
    "name",
    "pypi_package",
    "recommended_version",
    "confidence_available",
    "short_text_suitability",
    "deterministic",
    "maintenance",
]
detector_table[display_cols]
"""
        )
    )

    cells.append(
        md(
            """
### Preferred detector rationale

**Primary recommendation:** `lingua-language-detector` (import `lingua`)

Why over alternatives:

- Native confidence values support abstention (`UNCERTAIN`) rather than forcing labels
- Generally stronger on short/noisy text than `langdetect`
- Deterministic, offline, actively maintained, Apache-2.0
- No separate large model download (unlike fastText `lid.176.bin`)

**Alternative:** `fasttext-wheel` + pinned `lid.176.bin` — strong baseline but adds
~126 MB artifact management.

**Not recommended as primary:** `langdetect` (non-deterministic, weak short text, no confidence API).
"""
        )
    )

    cells.append(
        md(
            """
## 5. Dependency gate

If the preferred detector is **not already installed**, stop here and request
human dependency approval. **Do not pip install** inside this experiment run.
"""
        )
    )

    cells.append(
        code(
            """
gate = dependency_gate()
print(json.dumps(gate, indent=2))

if gate["status"] == "DEPENDENCY_APPROVAL_REQUIRED":
    print("\\n=== DEPENDENCY APPROVAL REQUIRED ===")
    print(f"Preferred package: {PREFERRED_DETECTOR['pypi_package']}=={PREFERRED_DETECTOR['recommended_version']}")
    print("Stop before detector validation or Nazario classification.")
"""
        )
    )

    cells.append(
        md(
            """
## 6. Validation dataset construction (Phase 4)

PhishFuzzer provides explicit `Language` metadata. Records are split by lineage:

- **A. Independent (non-Nazario-attributed)** — primary validation evidence
- **B. Nazario-attributed** — supplementary only (not independent of target corpus)
"""
        )
    )

    cells.append(
        code(
            """
from email_pipeline.experiments.exp01_nazario_language import build_validation_frames

validation = build_validation_frames(PROJECT_ROOT)
validation_summary = {k: v for k, v in validation.items() if not k.endswith("_frame")}
print(json.dumps(validation_summary, indent=2))

independent = validation["independent_frame"]
print("\\nIndependent language counts:")
print(independent["explicit_language_norm"].value_counts())
"""
        )
    )

    cells.append(
        md(
            """
## 7. Nazario contradiction baseline (diagnostic only)

Reproduce the prior audit's **contradiction checks** (mbox artifacts, RFC2047 flags,
visible non-Latin script) using the experiment's detector-input preprocessing.

These checks support error analysis — they are **not** the language classifier.
"""
        )
    )

    cells.append(
        code(
            """
from email_pipeline.experiments.exp01_nazario_language import (
    load_nazario_frame,
    summarize_nazario_contradiction_baseline,
)

nazario = load_nazario_frame(PROJECT_ROOT)
nazario_baseline = summarize_nazario_contradiction_baseline(nazario)
print(json.dumps(nazario_baseline, indent=2))
"""
        )
    )

    cells.append(
        md(
            """
## 9. Run experiment orchestrator & write reports

Writes validation metrics, predictions, Nazario outputs, and summary JSON under
`reports/email_preprocessing/experiments/exp01_nazario_language/`.

If validation is not accepted, Nazario classification artifacts are not produced.
"""
        )
    )

    cells.append(
        code(
            """
from email_pipeline.experiments.exp01_nazario_language import run_experiment

summary = run_experiment(PROJECT_ROOT)
print(json.dumps({k: v for k, v in summary.items() if not k.endswith('_frame')}, indent=2, default=str))

EXPERIMENT_STATUS = summary.get('execution_status')
VALIDATION_GATE = summary.get('validation_gate_result')
print('\\nExecution status:', EXPERIMENT_STATUS)
print('Validation gate:', VALIDATION_GATE)
"""
        )
    )

    cells.append(
        md(
            """
## 11. Quality-control review stage

Structured review of flagged Nazario records (script contradictions, uncertain
abstentions, low-confidence boundary cases, RFC2047 subjects, very-short text).

Outputs:

- `nazario_language_review_assessment.csv`
- `review_summary.json`
- `nazario_language_final_proposal.csv`
"""
        )
    )

    cells.append(
        code(
            """
from email_pipeline.experiments.exp01_nazario_review import run_review_stage

review_summary = run_review_stage(PROJECT_ROOT)
print(json.dumps(review_summary, indent=2))
"""
        )
    )

    cells.append(
        md(
            """
## 12. Pending-case resolution and frozen manifest

Final disposition of the 29 `REVIEW_PENDING` records and creation of the
frozen EXP01 language evidence manifest (`nazario_language_manifest_v1.csv`).

Outputs:

- `nazario_language_pending_resolution.csv`
- `nazario_language_manifest_v1.csv`
"""
        )
    )

    cells.append(
        code(
            """
from email_pipeline.experiments.exp01_nazario_finalize import run_finalize_stage

finalize_summary = run_finalize_stage(PROJECT_ROOT)
print(json.dumps(finalize_summary, indent=2))
"""
        )
    )

    cells.append(
        md(
            """
## 13. Conclusion

Review:

- `experiment_summary.json`
- `validation_metrics.json`
- `confidence_policy_analysis.csv`
- `nazario_language_predictions.csv` (if validation accepted)
- `nazario_language_review.csv` (if validation accepted)
- `nazario_language_manifest_v1.csv` (frozen EXP01 language evidence)

**Do not propagate EXP01 decisions into Notebook 02 without separate authorization.**
"""
        )
    )

    nb["cells"] = cells
    return nb


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
