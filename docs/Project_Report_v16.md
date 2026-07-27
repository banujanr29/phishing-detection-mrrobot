# Project Report v16

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Experiment G Design, G-dev Exploratory Run, and Full Confirmatory Replay-Memory Validation  
**Date:** 2026-07-25 (UTC)  
**Branch:** `feature/url-adaptive-learning-pipeline-v2`  
**Author:** Banujan Ravishankar  
**Master dataset SHA-256:** `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`

---

## 1. Executive Summary

This report documents **all research and engineering completed after Project Report v15**. Project Report v15 closed with Experiment F external DDAP validation on DeepURLBench (97 evaluations, 59 promotions, MODERATE EXTERNAL SUPPORT). Experiment F confirmed that frozen DDAP transfers to an independent stream, but also exposed **recent-window-only retraining limitations**: high recent F1 volatility and the complete exclusion of older adaptive rows once |A_elig| > W = 10,000.

This milestone completes the **final URL adaptive-learning experiment** by testing bounded replay memory:

\[
T_t^{G} = O \cup R_t \cup M_t
\]

against the Experiment F baseline:

\[
T_t^{F} = O \cup R_t
\]

where M_t is a fixed 5,000-row **Stratified Chronological Reservoir (SCR)** sample from older eligible adaptive history A_old,t.

### Scientific arc since v15

1. **Design** Experiment G mathematically (`docs/Experiment_G_Replay_Memory_Design.md`) — single-knob causal test, M = 5,000 pre-registered.
2. **Investigate** incremental XGBoost snapshot continuation (`docs/Incremental_XGBoost_Adaptation_Investigation.md`) — decision: run G first, snapshot deferred.
3. **Implement** SCR replay module, coupled F-vs-G orchestrator, analysis, plots, and 10 protocol tests.
4. **Execute G-dev** on first 25,000 chronological rows (~28 min) — SUPPORT H_G, PROCEED TO FULL G.
5. **Execute Full G** on complete 50,241-row frozen stream (~65 min) — STRONGLY SUPPORTED, REPLICATED.
6. **Author Notebook 13** with embedded dev + full outputs for viva presentation.

### Headline empirical results

| Stage | Stream rows | Saturated evals | Mean paired ΔRecent F1 | 95% Bootstrap CI | Verdict |
|-------|------------:|----------------:|-----------------------:|-----------------:|---------|
| **G-dev** | 25,000 | 30 | **+0.0172** | [+0.0093, +0.0248] | SUPPORT H_G → PROCEED |
| **Full G** | 50,241 | 78 | **+0.0205** | [+0.0155, +0.0254] | **STRONGLY SUPPORTED** |

**Replication:** Full G confirms G-dev direction with tighter CI entirely above zero — classified **REPLICATED**.

**Mechanism (C2 replay-only):** Weighted ΔF1 = **+0.041** on 874 holdout rows (vs 300 in G-dev) — evidence consistent with replay retaining useful old adaptive FE patterns.

**Architecture verdict:** **INCONCLUSIVE** — recent gain is real, but G-candidate historical F1 trails F at stream end and sequential δ accumulation persists.

**Critical distinction:** Experiment G changed **only** adaptive-memory construction. W, M, seed, FE v2, XGBoost hyperparameters, δ, threshold, and DDAP promotion rule remained frozen from Experiment F.

---

## 2. Objectives Completed

1. Author **Experiment G design document** with SCR algorithm, C1–C4 memory categories, pre-registered endpoints, and G-dev/full continuation rules.
2. Author **Incremental XGBoost investigation** — explicit decision not to use `xgb_model` continuation for G.
3. Implement **`src/ml/adaptive/replay_memory.py`** — stratified chronological reservoir sampling.
4. Implement **Experiment G orchestrator** (`src/ml/experiment_g.py`) — Tier-1 coupled F-vs-G counterfactual on frozen DeepURLBench.
5. Implement **post-run analysis** (`experiment_g_analysis.py`) — bootstrap, dev-vs-full replication, C2 consistency, coverage phases, final verdict.
6. Implement **figure generation** (`experiment_g_plots.py`) — 12 dissertation figures per run.
7. Add **10 protocol tests** (`tests/ml/test_experiment_g.py`) — all passed.
8. **Pre-register and execute G-dev** (25,000 rows, 49 evaluations, 0 leakage).
9. **Pre-register and execute Full G** (50,241 rows, 97 evaluations, 0 leakage).
10. Persist separate artefact trees: `reports/experiment_g/dev/` and `reports/experiment_g/full/`.
11. Author and execute **Notebook 13** (`notebooks/13_experiment_g_replay_memory.ipynb`) — Parts I–XV.
12. Fix **baseline bootstrap** for isolated experiment model directories (PSI drift reference from frozen train.csv).

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `docs/Experiment_G_Replay_Memory_Design.md` | Pre-registered G protocol (design phase) |
| `docs/Incremental_XGBoost_Adaptation_Investigation.md` | Snapshot continuation investigation; RUN G FIRST decision |
| `src/ml/adaptive/replay_memory.py` | SCR algorithm, C1–C4 classification helpers |
| `src/ml/experiment_g.py` | Coupled F-vs-G DDAP orchestration (dev + full) |
| `src/ml/experiment_g_analysis.py` | Bootstrap, replication, verdict, C2 analysis |
| `src/ml/experiment_g_plots.py` | Experiment G figure generation |
| `scripts/run_experiment_g.py` | CLI with `--full`, `--smoke`, `--max-rows` |
| `scripts/build_and_execute_notebook_13.py` | Notebook 13 builder/executor |
| `tests/ml/test_experiment_g.py` | Protocol tests (10/10 pass) |
| `notebooks/13_experiment_g_replay_memory.ipynb` | Complete G research record (executed) |
| `reports/experiment_g/dev/**` | G-dev artefacts (preserved) |
| `reports/experiment_g/full/**` | Full confirmatory artefacts |
| `docs/report-figures/v16/*` | This milestone's PNG figures |
| `docs/Project_Report_v16.md` / `.pdf` | This report |
| `scripts/generate_project_report_v16.py` | PDF generator |
| `scripts/generate_project_report_v16_figures.py` | Figure generator |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/ml/experiment_g.py` | Runtime tracking, baseline bootstrap fix, full-G stage support |
| `scripts/run_experiment_g.py` | `--full` flag routing to `reports/experiment_g/full/` |

**Explicitly not modified:** FE v2 extractors, champion XGBoost hyperparameters, DDAP constants (δ, W, H), Experiment F artefacts, frozen DeepURLBench stream, internal train/val/test splits.

---

## 5. Technical Implementation

### 5.1 Stratified Chronological Reservoir (SCR)

At train-end time t, eligible adaptive history A_elig(t) splits into:

- **R_t** — last W = 10,000 eligible rows (identical to Experiment F)
- **A_old,t** — all older eligible rows
- **M_t** — SCR sample of size min(5,000, |A_old,t|) with seed = 42

Per-class slot allocation uses floor stratification with remainder distribution. Within each class, **deterministic reservoir sampling** iterates A_old in chronological order. Assertions enforce M_t ∩ R_t = ∅ by prediction_id.

### 5.2 Coupled Tier-1 counterfactual design

At every drift-triggered retrain:

- **F-candidate:** TrainFromScratch(O ∪ R_t)
- **G-candidate:** TrainFromScratch(O ∪ R_t ∪ M_t)

Both evaluated on identical holdout H_t and historical validation. **Deployment follows F-candidate DDAP only** — G is counterfactual for hypothesis testing. This eliminates promotion-path confounding from the primary endpoint.

### 5.3 C1–C4 holdout memory categories

For each holdout FE vector v(x):

| Category | Condition | Hypothesis |
|----------|-----------|------------|
| C1 recent_seen | v ∈ V(R_t) | Baseline — pattern in recent window |
| C2 replay_only | v ∉ V(R_t), v ∈ V(M_t) | **Primary mechanism stratum** |
| C3 old_not_replayed | v ∈ V(A_old), not in C1/C2 | Coverage gap |
| C4 never_seen | v ∉ V(A_elig) | Novelty — replay cannot help |

Categories are mutually exclusive; every holdout row receives exactly one label.

### 5.4 Instrumentation per evaluation

Each retrain/evaluation persists: replay composition, temporal block origin, FE-vector coverage (V_M ∩ V_old / |V_old|), replay novelty fraction, redundancy audit, paired F-vs-G metrics, leakage audit, training runtime (F vs G seconds).

### 5.5 Primary endpoint

Paired mean ΔRecent F1 on saturated evaluations (|A_elig| ≥ 10,000):

\[
\bar{\Delta}_{pair} = \frac{1}{|\mathcal{T}|}\sum_{t \in \mathcal{T}} \left( F1_{recent}(G_t, H_t) - F1_{recent}(F_t, H_t) \right)
\]

Uncertainty: paired bootstrap B = 2000, seed = 42.

---

## 6. Research Decisions

| Decision | Rationale | Alternative rejected |
|----------|-----------|---------------------|
| M = 5,000 single size | Pre-registered; 2:1 recency-to-replay ratio | Sweep {2.5k, 10k} — would confound causal test |
| SCR resample each cycle | Reproducible from (A_elig, W, M, seed); simpler leakage audit | Persistent FIFO buffer — less representative |
| Tier-1 coupled counterfactual | Perfect paired comparison; F deployment unchanged | Independent G deployment — confounds promotion |
| Scratch XGBoost only | Isolates memory factor | Snapshot/`xgb_model` — deferred per investigation doc |
| G-dev 25k prefix first | Pre-registered stop/continue before full cost | Full 50k immediately — violates dev-first rule |
| No global-anchor δ gate | Isolates replay; δ gate change is separate architecture question | Anchor-v1.0 gate — future work |
| Generate baseline from train.csv | models/archive lacks baseline_v1.0.csv on this machine | Require Experiment F baseline file — not always present |

---

## 7. Challenges Encountered

1. **Missing baseline_distribution.csv** — first two Full G runs failed at first drift cycle; `models/archive/` has model joblib but no baseline CSV.
2. **Bootstrap early-exit skip** — partial Full G directory caused bootstrap_starting_v1 to skip baseline copy on retry.
3. **Dual-candidate runtime** — Full G trains two XGBoost models per retrain (~97 × 2 ≈ 194 fits); total wall-clock ~65 min.
4. **Late-stream coverage collapse** — fixed 5k memory covers only ~19% of old FE-vector diversity when |A_old| ≈ 40,000.
5. **C2 support still modest** — 874 rows full stream vs 24,587 C4 never-seen rows.
6. **Historical F1 trade-off** — G-candidate final historical F1 (0.898) below F-candidate (0.904).
7. **Volatility not improved** — G std 0.178 vs F std 0.176; only non-inferior within guard band.
8. **PowerShell stderr routing** — Python INFO logs appear as errors in background shell monitoring (cosmetic).

---

## 8. Solutions Implemented

1. **`_ensure_baseline_distribution()`** — copies from Experiment F artefacts if present; else generates from frozen `train.csv` FE columns.
2. **Separate artefact directories** — `dev/` and `full/` completely isolated; G-dev preserved as exploratory record.
3. **Runtime instrumentation** — `training_runtime.csv` and `runtime_statistics.json` per run; overhead ~0% measured.
4. **Dev-vs-full comparison table** — `dev_vs_full_comparison.csv` with replication classification.
5. **C2 consistency analysis** — per-evaluation G>F/G=F/G<F counts in `c2_consistency_analysis.csv`.
6. **Coverage phase reporting** — early/middle/late stream thirds for old-vector coverage trend.
7. **Notebook 13** — artefact-only reload; no retraining on open.

---

## 9. Screenshots / Diagrams

All figures stored as separate PNGs under `docs/report-figures/v16/` with large fonts for dissertation readability:

| File | Content |
|------|---------|
| `v16_milestone_timeline.png` | Chronology since Project Report v15 |
| `v16_g_protocol_diagram.png` | T^F vs T^G corpus construction |
| `v16_g_dev_vs_full_primary.png` | Primary endpoint and secondary metrics |
| `v16_paired_delta_full.png` | Full G F vs G F1 and Δ distribution |
| `v16_c1_c4_mechanism.png` | C1–C4 weighted F1 and support |
| `v16_replay_coverage_phases.png` | Early/middle/late coverage degradation |
| `v16_c2_consistency.png` | C2 evaluation outcome counts |
| `v16_url_pipeline_arc.png` | Experiments A–G research arc |
| `v16_g_verdict_summary.png` | Confirmatory verdict table |

Full G run figures additionally under `reports/experiment_g/full/figures/` (12 PNGs).

---

## 10. Next Development Tasks

1. **Dissertation final chapter** — integrate Experiments A–G as complete URL adaptive-learning arc; Experiment G closes the memory question.
2. **Conservative claims list** — use safe language: "improved recent temporal generalization" not "solved catastrophic forgetting."
3. **Architecture decision memo** — replay improves recent plasticity; historical δ accumulation and C4 novelty remain open problems.
4. **Future work (not implemented):** global-anchor historical gate, snapshot XGBoost continuation, production deployment evaluation.
5. **Optional engineering:** FastAPI deployment using F-style or G-style candidate policy (requires product decision beyond research scope).
6. **Email/phishing branch** — separate modality track (`notebooks/emails/`) continues independently of URL Experiment G closure.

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
| v15 | E post-mortem, DeepURLBench audit, Experiment F external validation, 59 promotions, Notebook 12 |
| **v16** | **Experiment G design, G-dev + Full G replay memory, STRONGLY SUPPORTED, Notebook 13, URL arc complete** |

Previous reports preserved: `docs/Project_Report_v15.md` / `.pdf`, and earlier versions.

---

## 12. Full G Confirmatory Results (Reference)

| Metric | Value |
|--------|------:|
| Stream rows | 50,241 |
| Evaluations | 97 |
| Saturated evaluations | 78 |
| Leakage violations | 0 |
| Mean paired ΔRecent F1 | +0.0205 |
| Bootstrap 95% CI | [+0.0155, +0.0254] |
| G wins / ties / losses | 69 / 1 / 8 |
| C2 weighted ΔF1 | +0.041 (874 rows) |
| Late old-vector coverage | 18.7% |
| F promotions / G counterfactual | 59 / 43 |
| Replay hypothesis verdict | STRONGLY SUPPORTED |
| Architecture verdict | INCONCLUSIVE |
| Total runtime | 3,882.9 s (~64.7 min) |

---

## 13. Images

PNG assets for this report live in `docs/report-figures/v16/` and are separate from the PDF for independent dissertation insertion.

---

*End of Project Report v16.*
