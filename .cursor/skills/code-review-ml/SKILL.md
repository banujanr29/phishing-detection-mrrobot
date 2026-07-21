---
name: code-review-ml
description: >-
  Reviews machine-learning implementations for data leakage, duplicated logic,
  unnecessary complexity, notebook/business-logic separation, and future reuse,
  then refactors only when architecture improves without behaviour change.
  Use after completing any ML package, training, evaluation, metrics, visualization,
  or dataset-prep implementation; when the user asks for an ML code review; or when
  finishing work under src/ml, notebooks/urls model notebooks, or related experiment code.
---

# Code Review ML

After completing any ML-related implementation, run this review before declaring the work done.

## Mandatory review

After completing any implementation:

- Review for data leakage.
- Review for duplicated logic.
- Review for unnecessary complexity.
- Review for notebook/business logic separation.
- Review for future reuse.
- Refactor only if it improves architecture without changing behaviour.

## How to review

Work through each bullet above. For every finding, state:

1. **Issue** — what is wrong or risky
2. **Where** — file / symbol
3. **Impact** — leakage, maintainability, or reuse risk
4. **Action** — leave as-is, or refactor (behaviour-preserving only)

If no issues are found for a bullet, say so explicitly.

## Data leakage checklist (ML)

Confirm:

- Train-only fitting for scalers, imputers, encoders, and feature selectors
- Validation/test used only for transform / predict / evaluate
- Identity / metadata columns (`url`, `source`) never enter model `X`
- No URL (or row-id) overlap across train / validation / test / demo when splits are loaded
- Development subsampling touches training only unless explicitly justified
- Probabilities / metrics never computed by mutating caller DataFrames in place unexpectedly
- Test set not used for model selection in baseline notebooks (selection on validation)

## Notebook vs package separation

Confirm:

- Business logic lives in `src/` (or shared modules), not notebooks
- Notebooks orchestrate: load → call package → display/save
- No duplicated metric, plot, train, or IO logic inside notebooks when package helpers exist
- Factories return unfitted models; training/evaluation stay in train/eval modules

## Future reuse

Confirm APIs remain usable by:

- Later notebooks (tuning, final eval, adaptive learning)
- FastAPI inference (fitted model + optional scaler, pathlib artefacts)
- Experiment scripts under `scripts/` / `experiments/`

Prefer dataclasses, typed public functions, and pathlib outputs over notebook-only globals.

## Refactor rules

- Do **not** change numerical behaviour, metrics, or public call contracts unless fixing a confirmed bug
- Prefer small extractions (shared validation, shared save helpers) over rewrites
- After any refactor, re-run a minimal smoke import / unit path for touched modules
- Summarize refactors in the final response

## Output format

```markdown
## ML code review

### Data leakage
- ...

### Duplicated logic
- ...

### Unnecessary complexity
- ...

### Notebook / business logic separation
- ...

### Future reuse
- ...

### Refactors applied
- None / list behaviour-preserving changes

### Residual risks
- ...
```
