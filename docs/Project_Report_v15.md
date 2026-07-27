# Project Report v15

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Experiment E Promotion Post-Mortem, DeepURLBench External Dataset Acquisition, and Experiment F External DDAP Validation  
**Date:** 2026-07-24 (UTC)  
**Branch:** `feature/url-adaptive-learning-pipeline-v2`  
**Author:** Banujan Ravishankar  
**Master dataset SHA-256:** `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`

---

## 1. Executive Summary

This report documents **all research and engineering completed after Project Report v14**. Project Report v14 closed with nine DDAP promotions on the PhiUSIIL tiered stream (Experiment E-dev, deployed **v1.0 → v1.9**). This milestone completes the adaptive-learning research arc with three deliverables:

1. **Experiment E promotion post-mortem** — deep analysis of all nine promotions (analysis only; no retuning).
2. **DeepURLBench external dataset acquisition and audit** — independent chronological URL corpus for external validation.
3. **Experiment F** — external temporal validation of the **already-frozen** DDAP policy on DeepURLBench without parameter retuning.

### Scientific arc since v14

1. **Analyse** all nine E-dev promotions: magnitude, mechanism (FP/FN), paired-bootstrap uncertainty, persistence, and sequential δ accumulation.
2. **Acquire** DeepURLBench via remote parquet row-group reads (1.09 GB corpus not stored locally).
3. **Audit** a ~50k two-day chronological slice; extract FE v2; quantify overlap, redundancy, and unseen-vector fraction.
4. **Freeze** a leakage-clean external stream by removing 158 normalized internal overlaps.
5. **Pre-register** Experiment F before any model results (W, H, δ, promotion rule, starting model v1.0).
6. **Implement** Experiment F orchestration with seven protocol tests and smoke validation.
7. **Execute** Experiment F once on the full frozen stream (50,241 rows, ~43 min runtime).
8. **Author** Notebook 12 with embedded outputs for viva presentation.

### Headline empirical results

| Study | Dataset | Evaluations | Promotions | Primary outcome |
|-------|---------|------------:|-----------:|-----------------|
| E post-mortem | PhiUSIIL (E-dev artefacts) | 57 | 9 (15.8%) | Mean promoted ΔRecent F1 ≈ **0.00411**; 0/9 bootstrap CIs exclude zero; **WEAK POSITIVE EVIDENCE** |
| DeepURLBench audit | External slice | — | — | 50,399 rows; 0 raw internal overlap; 158 normalized overlap (removed for F) |
| **Experiment F** | DeepURLBench frozen | **97** | **59 (60.8%)** | 0 leakage violations; final **v1.59**; sequential δ accumulation **−0.0137 F1** vs v1.0; **MODERATE EXTERNAL SUPPORT** |

**Critical distinction:** Experiment F is **not** a tuning experiment. δ = 0.004945, W = 10,000, H = 500, and threshold = 0.5 were frozen from Experiment E. Zero promotions would have been scientifically valid.

**Recommendation from E post-mortem:** Do **not** run full-scale progressive Experiment E — dev evidence is sufficient. Experiment F closes the external-validation question instead.

### What remained frozen (Experiment F)

- Feature Engineering: `fe_v2_canonical` / matrix `v2` (18 approved features)
- Champion learner: XGBoost with Notebook 07 hyperparameters
- Drift detector: PSI **∧** KS **∧** Performance (thresholds unchanged)
- DDAP: W = 10,000, H = 500, δ = 0.004945, threshold = 0.5, PPAW OFF
- URL normalization: existing `normalize_url()` implementation only
- Starting deployed model: **v1.0** (not E-dev v1.9)
- Retraining corpus: `original_train ∪ latest W external rows` (no PhiUSIIL history)

---

## 2. Objectives Completed

1. Implement **Experiment E promotion post-mortem** module (`src/ml/experiment_e_promotion_postmortem.py`) consuming persisted artefacts only.
2. Generate **17-part post-mortem analysis** under `reports/experiment_e/dev/promotion_postmortem/` (tables, figures, markdown verdict).
3. Update **Notebook 11** with §13 Promotion Post-Mortem and execute with embedded outputs.
4. Acquire **DeepURLBench** via `scripts/prepare_deepurlbench_external.py` (fsspec HTTP + pyarrow column pruning).
5. Author **dataset audit** (`reports/external_validation/deepurlbench_dataset_audit.md`) with overlap, FE v2, and temporal statistics.
6. Implement **stream freeze** (`src/ml/experiment_f_freeze.py`) removing raw OR normalized internal overlaps.
7. Create **Experiment F pre-registration** and `configuration.json` before model execution.
8. Implement **Experiment F orchestration** (`src/ml/experiment_f.py`), analysis (`experiment_f_analysis.py`), and plots (`experiment_f_plots.py`).
9. Add **seven protocol tests** in `tests/ml/test_experiment_f.py` (all passed).
10. Execute **smoke test** (H=50, W=100, 600 rows) confirming zero leakage.
11. Execute **full Experiment F** once on 50,241-row frozen stream — 97 evaluations, 59 promotions, 0 leakage violations.
12. Recompute **persistence analysis** from archived model versions (2,751 future-block comparisons).
13. Generate **11 dissertation figures** under `reports/experiment_f/figures/`.
14. Author and execute **Notebook 12** (`notebooks/12_experiment_f_external_ddap_validation.ipynb`).

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/experiment_e_promotion_postmortem.py` | E-dev promotion deep analysis (bootstrap, persistence, FP/FN) |
| `scripts/run_experiment_e_promotion_postmortem.py` | Post-mortem CLI runner |
| `scripts/prepare_deepurlbench_external.py` | DeepURLBench remote acquisition |
| `src/ml/experiment_f_freeze.py` | Internal overlap removal + stream freeze |
| `src/ml/experiment_f.py` | Experiment F DDAP orchestration |
| `src/ml/experiment_f_analysis.py` | Post-run analysis (bootstrap, persistence, verdict) |
| `src/ml/experiment_f_plots.py` | Experiment F figure generation |
| `scripts/freeze_deepurlbench_experiment_f.py` | Stage 1 freeze runner |
| `scripts/run_experiment_f.py` | Experiment F CLI (+ smoke mode) |
| `scripts/recompute_experiment_f_persistence.py` | Persistence recompute from archive |
| `scripts/build_and_execute_notebook_12.py` | Notebook 12 builder/executor |
| `tests/ml/test_experiment_f.py` | Experiment F protocol tests (7) |
| `notebooks/12_experiment_f_external_ddap_validation.ipynb` | Experiment F viva notebook |
| `data/external/deepurlbench/deepurlbench_external_50k.parquet` | Audited identity slice |
| `data/external/deepurlbench/deepurlbench_external_frozen.parquet` | Leakage-clean frozen stream |
| `data/external/deepurlbench/*_metadata.json` | Slice and frozen metadata + SHA-256 |
| `reports/external_validation/*` | DeepURLBench audit artefacts |
| `reports/experiment_e/dev/promotion_postmortem/*` | E post-mortem outputs |
| `reports/experiment_f/**` | Full Experiment F artefacts |
| `docs/report-figures/v15/*` | This milestone's PNG figures |
| `docs/Project_Report_v15.md` / `.pdf` | This report |
| `scripts/generate_project_report_v15.py` | PDF generator |
| `scripts/generate_project_report_v15_figures.py` | Figure generator |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `notebooks/11_experiment_e_dual_distribution_promotion.ipynb` | Added §13 Promotion Post-Mortem; re-executed |
| `.gitignore` | External data and cache exclusions |

**Explicitly not modified:** FE v2 extractors, champion XGBoost hyperparameters, drift thresholds, DDAP constants (δ, W, H), internal train/val/test splits.

---

## 5. Technical Implementation

### 5.1 Experiment E promotion post-mortem

The post-mortem module consumes **persisted Experiment E-dev artefacts only** — no retraining, no promotion-rule changes. It answers whether the nine promotions were meaningful, robust, and persistent.

#### 5.1.1 Promotion rule (frozen, for reference)

\[
\text{PROMOTE candidate} \iff
\begin{cases}
\text{overlap\_count} = 0 \\
F1_{\text{candidate}}^{\text{recent}} > F1_{\text{deployed}}^{\text{recent}} \\
F1_{\text{candidate}}^{\text{hist}} \geq F1_{\text{deployed}}^{\text{hist}} - \delta
\end{cases}
\]

with \(\delta = 0.004945\) pre-registered before E-dev execution.

#### 5.1.2 Paired bootstrap uncertainty

For each promotion, per-sample holdout predictions enable paired resampling:

\[
\Delta F1^{(b)} = F1\big(y^{(b)}, \hat{y}_{\text{candidate}}^{(b)}\big) - F1\big(y^{(b)}, \hat{y}_{\text{deployed}}^{(b)}\big)
\]

with \(B = 2000\) bootstrap draws, fixed seed 42. The 95% CI uses the 2.5th and 97.5th percentiles of \(\{\Delta F1^{(b)}\}\).

**Post-mortem result:** 0/9 promotions had bootstrap CI lower bound > 0.

#### 5.1.3 Key post-mortem findings

| Metric | Value |
|--------|------:|
| Promotions | 9 (1 Medium, 8 Hard, 0 Easy) |
| Mean promoted ΔRecent F1 | 0.004112 |
| Median promoted ΔRecent F1 | 0.003012 |
| Range | [0.001156, 0.018477] |
| Microscopic (< 0.001) | 0 |
| Primary mechanism | Fewer false negatives (1–2 prediction flips) |
| Sequential δ accumulation vs v1.0 | **No** (final hist F1 +0.000231 vs v1.0) |
| Evidence classification | **WEAK POSITIVE EVIDENCE** |
| Full Experiment E recommendation | **DO NOT RUN** |

#### 5.1.4 Why post-mortem before Experiment F

Experiment E demonstrated that DDAP *can* promote under dual-world gates. Before external validation, the dissertation requires honest assessment of promotion magnitude, statistical fragility, and persistence. The post-mortem established that promotions are real but small and rarely bootstrap-significant — setting conservative expectations for Experiment F.

---

### 5.2 DeepURLBench acquisition and audit

#### 5.2.1 Acquisition method

The full DeepURLBench parquet (1.09 GB) is **not** stored locally. Acquisition uses:

1. Hugging Face `urls_without_dns.parquet` URL
2. **fsspec** HTTP filesystem with range reads
3. **PyArrow** row-group iteration with column pruning (`first_seen`, `label` for scan; `url`, `first_seen`, `label` for slice)
4. Label filter: benign → 0, phishing → 1; **malware excluded**

This satisfies the safety constraint: URLs are offline strings; no HTTP requests to phishing URLs.

#### 5.2.2 Selected temporal slice

| Property | Value |
|----------|------:|
| Range | 2022-12-01 00:00:00 → 2022-12-02 23:59:59 |
| Pre-clean rows | 50,399 |
| Benign / phishing | 41,964 / 8,435 |
| Prevalence | 16.74% |
| Selection criterion | Timestamp only — not difficulty or model performance |

#### 5.2.3 Overlap and FE v2 audit (pre-clean)

| Check | Result |
|-------|-------:|
| Raw overlap with train/val/test | 0 |
| Normalized overlap with train/val/test | 158 |
| PhiUSIIL overlap (raw / normalized) | 69 / 338 |
| FE v2 extraction success | 100% |
| Unique FE v2 vectors | 24,391 |
| FE redundancy | 51.6% |
| Rows with FE vectors seen in train | 28.2% |
| Unseen FE vectors | **71.8%** |
| Cross-dataset FE label conflicts | 851 (retained by design) |

---

### 5.3 Experiment F stream freeze (Stage 1)

Experiment F applies a **stricter leakage policy** than the audit slice:

\[
\text{REMOVE row } r \iff
\big(\text{url}(r) \in \mathcal{U}_{\text{raw}}\big)
\;\lor\;
\big(\text{normalize\_url}(\text{url}(r)) \in \mathcal{U}_{\text{norm}}\big)
\]

where \(\mathcal{U}\) is the union of train, validation, and test URL sets.

**Not removed:** FE-vector collisions, PhiUSIIL overlaps, or the 851 label conflicts.

| Metric | Value |
|--------|------:|
| Rows removed | 158 (all normalized-only) |
| Final rows | 50,241 |
| Post-clean raw overlap | 0 |
| Post-clean normalized overlap | 0 |
| PhiUSIIL overlap retained | 54 raw / 321 normalized |
| Chronological ordering | `first_seen` asc, then `source_row_index` asc |
| Frozen SHA-256 | `496adde22e57a4f7e5f0e90d5f534f2de4d47b6b701775b5fd6b80fe257e8640` |

---

### 5.4 Experiment F DDAP protocol

Experiment F reuses the frozen DDAP temporal semantics from Experiment E with these external-specific constraints:

**Retraining corpus:**

\[
\mathcal{D}_{\text{train}} = \mathcal{D}_{\text{original}} \cup \text{RWR}_{W=10{,}000}(\mathcal{A}_{\text{eligible}})
\]

where \(\mathcal{A}_{\text{eligible}}\) contains only verified DeepURLBench observations whose holdout evaluation has completed. **PhiUSIIL adaptive history is excluded.**

**Temporal leakage invariant (asserted every evaluation):**

\[
\text{IDs}_{\text{candidate\_train}} \cap \text{IDs}_{\text{recent\_holdout}} = \emptyset
\]

If \(\lvert\text{overlap}\rvert > 0\): evaluation marked **INVALID**, promotion prohibited.

**Dual evaluation worlds:**

| World | Dataset | Purpose |
|-------|---------|---------|
| A — Plasticity | Next unseen H=500 DeepURLBench rows | Recent F1 comparison |
| B — Stability | Frozen original validation set | Historical F1 non-inferiority |

**δ rationale (documented, not recomputed):**

\[
\delta = 0.004945 \quad \text{(established during Experiment E development)}
\]

Experiment F carries δ forward unchanged so DeepURLBench remains an **external validation** dataset, not a tuning dataset.

**Starting model:** v1.0 original supervised champion in an **isolated** version manager under `reports/experiment_f/adaptive_models/` — not E-dev v1.9.

---

### 5.5 Experiment F execution results

| Metric | Value |
|--------|------:|
| Stream rows processed | 50,241 |
| Drift cycles | 100 |
| Retrains attempted | 98 |
| DDAP evaluations | 97 |
| Valid evaluations | 97 |
| Leakage violations | **0** |
| Promotions | **59** (60.8%) |
| Rejections | 38 |
| First promotion at index | 499 |
| Final model | **v1.59** |
| Runtime | 2,585.6 s (~43 min) |
| Mean ΔRecent F1 (all evals) | +0.00568 |
| Promoted mean / median ΔRecent F1 | +0.01374 / +0.00871 |
| v1.0 historical F1 | 0.9171 |
| Final historical F1 | 0.9037 |
| Max degradation from v1.0 | **0.0137** |
| Sequential δ accumulation | **Yes** |
| Bootstrap CIs excluding zero | 14 / 59 |
| Persistence positive rate | 60.5% (2,751 comparisons) |
| Verdict | **MODERATE EXTERNAL SUPPORT** |

#### 5.5.1 E vs F selectivity comparison

| Metric | Experiment E | Experiment F |
|--------|-------------:|-------------:|
| Promotion rate | 15.8% | **60.8%** |
| Mean ΔRecent F1 | +0.00057 | +0.00568 |
| Promoted mean ΔRecent F1 | +0.00411 | +0.01374 |
| Final Δ hist F1 vs v1.0 | +0.00023 | **−0.0135** |
| Sequential δ accumulation | No | **Yes** |

**Interpretation:** Frozen DDAP **transfers** to DeepURLBench (59 valid promotions, zero leakage) but is **far less selective** externally. The per-step stability gate compares against the **current** deployed model, not v1.0, allowing cumulative historical drift exceeding δ.

#### 5.5.2 FE seen vs unseen (diagnostic)

| Segment | n samples | Deployed F1 | Candidate F1 |
|---------|----------:|------------:|-------------:|
| Seen in train | 13,577 | 0.292 | 0.295 |
| Unseen in train | 34,923 | 0.378 | 0.390 |

Adaptation improved both segments; unseen vectors had higher absolute F1 (different prevalence/context on external stream).

---

### 5.6 Protocol tests and smoke validation

Seven tests in `tests/ml/test_experiment_f.py`:

| Test | Validates |
|------|-----------|
| `test_protocol_frozen_parameters` | W=10k, H=500, δ=0.004945, threshold=0.5, PPAW off |
| `test_freeze_removes_internal_overlaps` | Raw and normalized internal overlap = 0 post-freeze |
| `test_chronology_and_no_label_ordering` | Monotonic `first_seen`; tie-break not label-based |
| `test_bootstrap_v1_isolated` | v1.0 seeded in isolated experiment model dir |
| `test_leakage_audit_disjoint` | Train/holdout ID sets disjoint |
| `test_smoke_run_produces_valid_artefacts` | End-to-end smoke with zero leakage |
| `test_per_sample_predictions_align_with_metrics` | Placeholder for aggregate alignment |

**Smoke configuration:** H=50, W=100, 600 stream rows, temp output directory. **Result:** PASS — zero leakage, artefacts written.

---

## 6. Research Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| E post-mortem before F | Analysis-only on E-dev artefacts | Quantify promotion fragility before external claims |
| Do not run full Experiment E | Accept E-dev as sufficient | 9 promotions, 0 leakage; post-mortem shows weak inferential support |
| External dataset | DeepURLBench | Independent source, natural chronology, no internal raw overlap |
| Stricter F leakage policy | Remove raw OR normalized internal overlap | External validation requires cleanest boundary |
| Do not remove FE collisions | Retain 851 conflicts | Part of frozen-representation generalization challenge |
| Do not remove PhiUSIIL overlap | Flag only | Primary boundary is internal train/val/test; sensitivity analysis post-hoc |
| Starting model F | v1.0, not v1.9 | Test whether DDAP adapts original champion independently |
| Exclude PhiUSIIL from F training | External-only adaptive history | Isolate external adaptation from E-dev state |
| δ frozen from E | 0.004945 unchanged | Prevent DeepURLBench becoming tuning dataset |
| Single F execution | No reruns on disappointing outcome | Pre-registered external validation integrity |
| Persistence recompute | Archive model versions | Inline replaced-model snapshots not persisted during run; archive provides valid counterfactual |
| Verdict taxonomy | MODERATE EXTERNAL SUPPORT | Valid promotions + persistence, but high churn and δ accumulation |

---

## 7. Challenges Encountered

1. **PyArrow cannot read Hugging Face URLs directly** — required fsspec HTTP wrapper for remote parquet access.
2. **Full corpus size (1.09 GB)** — column pruning and row-group reads essential; full file not stored locally.
3. **Normalized-only internal overlap (158 rows)** — audit slice retained overlaps; Experiment F required recomputation and removal.
4. **High external promotion rate (60.8%)** — DDAP much less selective on DeepURLBench than PhiUSIIL (15.8%).
5. **Sequential δ accumulation** — per-step gate vs current deployed model allows −0.0137 F1 drift from v1.0 despite individually valid promotions.
6. **Bootstrap significance sparse** — only 14/59 F promotions have CI lower bound > 0.
7. **Replaced-model snapshots missing** — inline `joblib.dump` during run did not persist; persistence recomputed from archive metadata chain.
8. **PowerShell stderr routing** — INFO logs from Python appeared as errors in background shell monitoring (cosmetic only).
9. **Test fixture runtime** — freeze + smoke tests take ~2.5 min each due to overlap recomputation on 50k rows.

---

## 8. Solutions Implemented

1. **`prepare_deepurlbench_external.py`** — remote acquisition with fsspec + pyarrow column pruning.
2. **`experiment_f_freeze.py`** — deterministic overlap removal, chronology sort, PhiUSIIL flags, SHA-256 hash.
3. **Isolated Experiment F model directory** — bootstrap v1.0 without touching production or E-dev deployed state.
4. **`experiment_f.py`** — full DDAP orchestration mirroring E semantics with external tier and per-sample predictions.
5. **`experiment_f_analysis.py`** — bootstrap, persistence, FE seen/unseen, PhiUSIIL sensitivity, E-vs-F comparison, verdict classification.
6. **`recompute_experiment_f_persistence.py`** — 2,751 counterfactual comparisons from archived model versions.
7. **Seven protocol tests + smoke** — correctness validation before full 50k run.
8. **Notebook 12** — artefact-only viva notebook executed via nbclient.
9. **E post-mortem module** — 17-part analysis with 8 figures under `promotion_postmortem/`.

---

## 9. Screenshots / Diagrams

All figures stored as separate PNGs under `docs/report-figures/v15/` with large fonts for dissertation readability:

| File | Content |
|------|---------|
| `v15_milestone_timeline.png` | Chronology since Project Report v14 |
| `v15_e_postmortem.png` | E-dev promotion magnitude and tier breakdown |
| `v15_deepurlbench_audit.png` | DeepURLBench audit summary table |
| `v15_f_ddap_protocol.png` | External DDAP temporal protocol diagram |
| `v15_e_vs_f_comparison.png` | E vs F descriptive comparison |
| `v15_f_outcomes.png` | F ΔRecent F1 and sequential historical drift |
| `v15_f_persistence.png` | Promoted vs replaced on future holdouts |
| `v15_f_tests.png` | Protocol test summary (7/7 pass) |

Experiment F run figures additionally under `reports/experiment_f/figures/` (11 PNGs).

---

## 10. Next Development Tasks

1. **Dissertation final chapter** — integrate Experiments A–F as complete causal chain ending with external validation verdict.
2. **Conservative claims list** — use Experiment F `safe_to_claim` / `not_safe_to_claim` in dissertation discussion.
3. **Address sequential δ accumulation** — discuss per-step vs anchor-v1.0 stability as limitation (future work: cumulative gate).
4. **Archive Experiment F reproducibility manifest** — frozen stream SHA, configuration.json, preregistration, runtime log.
5. **Do not retune DDAP on F outcomes** — external validation is closed; no Experiment G.
6. **Optional:** FastAPI deployment using final F model or revert-to-v1.0 policy decision (engineering, not research).

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v02–v08 | Dataset → FE → baselines → tuning |
| v09 | Notebook 08 test evaluation + SHAP |
| v10 | Adaptive backend foundation |
| v11 | PhiUSIIL RCA + FE v2 decision |
| v12 | FE v2 implementation, NB04–08, deploy bootstrap |
| v13 | NB09 Experiment A, rejection analysis, MAGG, PPAW design |
| v14 | PPAW + Hard validation, RCA-2, Experiment D, RCA-3, Experiment E (DDAP), 9 promotions |
| **v15** | **E post-mortem, DeepURLBench audit, Experiment F external validation, 59 promotions, Notebook 12** |

Previous reports preserved: `docs/Project_Report_v14.md` / `.pdf`, and earlier versions.

---

## 12. Images

PNG assets for this report live in `docs/report-figures/v15/` and are separate from the PDF for independent dissertation insertion.

---

*End of Project Report v15.*
