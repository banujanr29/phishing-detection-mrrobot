# Email Corpus v1 — Exploratory Data Analysis Methodology

**EDA version:** `email_eda_v1`

## Purpose

Read-only descriptive analysis of frozen Email Corpus v1 TRAIN and VALIDATION partitions
prior to training-policy confirmation and baseline modelling.

## Populations

| Population | Text inspected | Purpose |
|------------|----------------|---------|
| TRAIN | Yes | Primary exploratory discovery |
| VALIDATION | Yes (diagnostic comparison) | Non-training descriptive comparison |
| TEST | **No** | Hash/count metadata verification only |

## Boundaries

This EDA does **not**:

- modify frozen artifacts
- select training ratios or features
- train production models
- evaluate TEST content
- alter preprocessing or leakage groups

## Analyses performed

1. Partition/class/source composition
2. Source-shortcut risk quantification
3. Subject/body/combined text length and missingness
4. Lightweight HTML and URL prevalence diagnostics
5. TRAIN-only lexical frequency summaries (analysis-only vectorizer)
6. Quality/artifact pattern diagnostics
7. Leakage-group descriptive characteristics
8. EXP04 training-ratio implications (read-only context)

## Interpretation policy

Observed class imbalance, source association, and text-length differences are documented
as modelling risks, not blockers, unless they indicate data-integrity failure.
