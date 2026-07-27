# Project Report v17

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Post-Experiment Mixed-Distribution Evaluation Design & Execution (Notebook 14)  
**Date:** 2026-07-25 (UTC)  
**Branch:** `feature/url-adaptive-learning-pipeline-v2`  
**Author:** Banujan Ravishankar  
**Master dataset SHA-256:** `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`

---

## 1. Executive Summary

This report documents **all research and engineering completed after Project Report v16**. Project Report v16 closed the URL adaptive-learning arc with Experiment G (bounded replay memory, STRONGLY SUPPORTED, REPLICATED on DeepURLBench Dec 2022). v16 established that replay improves **in-stream recent temporal generalization** relative to recent-window-only retraining (F).

This milestone addresses a **different scientific question** that neither Historical F1 nor rolling Recent F1 alone can answer:

> How do endpoint models perform across the **original internal distribution**, a **genuinely later external distribution**, and a **controlled 50:50 mixed population**?

This is **not Experiment H** and **not** adaptive learning. It is a **post-experiment snapshot evaluation** of already-trained models (v1.0, F v1.59 deployed, recovered G counterfactual).

### Scientific arc since v16

1. **Audit and design** — `docs/Final_Mixed_Distribution_Evaluation_Design.md` (data availability, leakage policy, three-world protocol).
2. **Decision:** PARTIALLY — can run as additional evaluation (historical test previously used for v1.0 in NB08; January 2023 recent slice genuinely untouched).
3. **Phase 1** — Construct and freeze Historical_Final, Recent_Final (Jan 2023 DeepURLBench), Mixed_Final (50:50 stratified).
4. **Phase 2** — Recover final G counterfactual from Experiment G logs; **G_RECOVERY_VERIFIED** against holdout metrics.
5. **Phase 3** — Score v1.0, F v1.59, G at threshold 0.5 on three frozen worlds; paired bootstrap (B=2000, seed=42).
6. **Notebook 14** — Executed post-experiment evaluation record (artefact-only reload).

### Headline endpoint results (F1)

| Model | Historical_Final | Recent_Final (Jan 2023) | Mixed_Final (50:50) |
|-------|----------------:|------------------------:|--------------------:|
| **v1.0** (original champion) | **0.924** | 0.408 | 0.467 |
| **F v1.59** (deployed endpoint) | 0.912 | 0.570 | 0.625 |
| **G counterfactual** (recovered) | 0.905 | **0.593** | **0.645** |

**Primary bootstrap (Mixed, F − v1.0):** ΔF1 = **+0.158**, 95% CI **[+0.154, +0.162]**.

**Interpretation:** Adaptation **significantly improves** forward-temporal and mixed evaluation vs v1.0, with a **small historical stability cost**. Absolute recent F1 remains **moderate** (~0.57–0.59) — relative improvement ≠ deployment-ready quality. Experiment G conclusions are **unchanged**.

---

## 2. Objectives Completed

1. Author **Final Mixed-Distribution Evaluation Design** — complete data inventory, leakage audit, three-world protocol, G recovery plan.
2. **Phase 1:** Freeze `historical_final_test.parquet` from designated `test.csv` (106,359 rows).
3. **Phase 1:** Extract January 2023 DeepURLBench slice (50,000 pre-clean → 49,883 post-clean); overlap removal vs train/val/test/F-G stream.
4. **Phase 1:** Construct Mixed_Final (49,883 + 49,883 = 99,766 rows, seed=42 stratified historical + chronological recent).
5. **Phase 1:** Persist `final_test_metadata.json`, `test_freeze_manifest.json`, `dataset_audit.md`, `preregistration.md` **before any model scoring**.
6. **Phase 2:** Recover final G counterfactual at eval `ca68de99` (train_end=49,499, SCR M=5,000, seed=42).
7. **Phase 2:** Verify recovered G against Experiment G logged metrics — **exact match** on recent holdout and historical validation F1.
8. **Phase 3:** Evaluate v1.0, F v1.59, G on Historical / Recent / Mixed worlds at threshold 0.5.
9. **Phase 3:** Paired bootstrap comparisons, FE-vector familiarity analysis, confusion-matrix error decomposition.
10. Author and execute **Notebook 14** (`notebooks/14_final_model_evaluation.ipynb`).

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `docs/Final_Mixed_Distribution_Evaluation_Design.md` | Pre-execution design + data audit |
| `src/ml/final_model_evaluation.py` | Three-phase pipeline (freeze, G recovery, scoring) |
| `scripts/run_final_model_evaluation.py` | CLI orchestrator |
| `scripts/build_and_execute_notebook_14.py` | Notebook 14 builder/executor |
| `notebooks/14_final_model_evaluation.ipynb` | Post-experiment evaluation record (executed) |
| `data/final_evaluation/historical_final_test.parquet` | Frozen historical component |
| `data/final_evaluation/recent_final_test.parquet` | Frozen January 2023 recent component |
| `data/final_evaluation/mixed_final_test.parquet` | Frozen 50:50 mixture |
| `data/final_evaluation/final_test_metadata.json` | Complete freeze metadata + SHA-256 |
| `reports/final_model_evaluation/**` | Metrics, bootstrap, figures, G model, preregistration |
| `docs/Project_Report_v17.md` / `.pdf` | This report |
| `scripts/generate_project_report_v17*.py` | Report generators |
| `docs/report-figures/v17/*` | Milestone figures |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| *(none)* | No changes to Experiments A–G protocols, models, FE v2, DDAP, or frozen F/G stream |

All new work is isolated under `data/final_evaluation/`, `reports/final_model_evaluation/`, and new scripts/modules.

---

## 5. Technical Implementation

### 5.1 Three evaluation worlds

| World | Data | Question answered |
|-------|------|-------------------|
| **Historical_Final** | `datasets/ml/test.csv` (106,359) | Does adaptation retain original-distribution performance? |
| **Recent_Final** | DeepURLBench Jan 2023 (49,883) | Does adaptation generalize forward to untouched external URLs? |
| **Mixed_Final** | 50:50 row-balanced mixture (99,766) | Combined performance under controlled distribution stress test |

Mixed F1 is computed from a **single combined confusion matrix** — not `(F1_H + F1_R) / 2`.

### 5.2 Recent_Final acquisition

- **Source:** HuggingFace DeepURLBench remote parquet (column-pruned row-group reads).
- **Selection rule:** First 50,000 benign+phishing rows chronologically from **2023-01-01** (timestamp-only; no model-based selection).
- **Temporal bounds (post-clean):** 2023-01-01 00:00:10 → 2023-01-03 13:04:41.
- **Prevalence:** 21.5% phishing (vs 6.1% historical).
- **Overlap removed:** 117 rows (116 normalized-only, 1 both); 0 overlap with F/G frozen stream post-clean.
- **FE familiarity:** 34.3% of rows have FE vectors seen in original train.

### 5.3 Mixed_Final construction

```
N = min(n_historical, n_recent) = 49,883
Historical_Final_50 = stratified sample(seed=42) from test.csv
Recent_Final_50     = chronological first N rows from cleaned recent
Mixed_Final         = concat (99,766 rows, 50% historical / 50% recent by row count)
```

Natural class prevalence preserved within each component — not rebalanced to 50% phishing.

### 5.4 G counterfactual recovery

Experiment G never persisted G-candidate joblibs (in-memory only). Recovery:

1. Rebuild eligible adaptive frame (stream indices 0..49,499 from frozen F/G parquet).
2. Apply `build_rwr_and_replay_frames(W=10,000, M=5,000, seed=42)`.
3. `TrainFromScratch(O ∪ R_t ∪ M_t)` via `RetrainingEngine` (identical hyperparameters).
4. Verify on Experiment G eval `ca68de99` holdout (500 rows) and validation set.

**Verification:** Recent F1 = 0.3655 (exact), Historical F1 = 0.8983 (exact).

### 5.5 Models evaluated (threshold = 0.5)

| Label | Artefact | Role |
|-------|----------|------|
| v1.0 | `models/archive/model_v1.0.joblib` | Original supervised champion |
| F v1.59 | `reports/experiment_f/adaptive_models/deployed/current_model.joblib` | Final **deployed** external DDAP endpoint |
| G | `reports/final_model_evaluation/models/recovered_final_g_candidate.joblib` | Final **counterfactual** (never deployed) |

---

## 6. Research Decisions

| Decision | Rationale |
|----------|-----------|
| PARTIALLY valid (not "final test") | Historical test.csv used once for v1.0 in NB08; recent slice genuinely untouched |
| January 2023 recent slice | Chronologically after F/G Dec 2022; pre-registered temporal rule only |
| 50:50 row-balanced mixture | Controlled stress test — not a claim about production traffic mix |
| Combined CM for Mixed F1 | F1 is nonlinear; averaging component F1s prohibited |
| Preserve natural prevalence per component | Do not rebalance phishing to inflate F1 |
| G recovery before new-test scoring | Prevents new results from influencing reconstruction |
| No changes to A–G | Post-experiment evaluation isolated from experiment protocols |
| Label "G counterfactual" not "deployed" | G never drove DDAP promotion path |

---

## 7. Challenges Encountered

1. **G model not persisted** — Experiment G stored G candidates in memory only; recovery required deterministic retrain from logged windows.
2. **Historical test prior use** — v1.0 already scored in NB08; cannot claim never-inspected for baseline.
3. **Bootstrap runtime** — Initial 2000×sklearn F1 on 100k rows hung; optimized to vectorized TP/FP/TN/FN counting.
4. **Prevalence shift** — Historical 6.1% vs recent 21.5% phishing complicates cross-world comparison.
5. **Absolute vs relative performance** — Large FP reduction for F/G on recent, but absolute F1 still ~0.57–0.59.
6. **First pipeline run interrupted** — Phase 1–2 completed; Phase 3 re-run after bootstrap optimization.

---

## 8. Solutions Implemented

1. **`recover_final_g_candidate()`** — Rebuilds O∪R∪M corpus at final eval; verifies against logged Experiment G metrics.
2. **Hard freeze checkpoint** — `test_freeze_manifest.json` with SHA-256 before any predictions.
3. **Fast paired bootstrap** — Inline F1 from confusion counts per bootstrap replicate.
4. **Three-phase isolation** — No model scoring during dataset construction (Phase 1).
5. **Notebook 14 artefact-only** — Reloads frozen parquets and reports; no retraining on open.
6. **Explicit limitation disclosure** — NB08 prior use, artificial 50:50 mix, reconstructed G documented throughout.

---

## 9. Screenshots / Diagrams

| File | Content |
|------|---------|
| `v17_milestone_timeline.png` | Chronology since Project Report v16 |
| `v17_three_worlds_diagram.png` | Historical / Recent / Mixed evaluation worlds |
| `v17_f1_three_worlds.png` | F1 grouped bar chart (v1.0, F, G) |
| `v17_dataset_construction.png` | Phase 1 freeze pipeline |
| `v17_g_recovery_verification.png` | Expected vs recovered G metrics |
| `v17_bootstrap_mixed.png` | Bootstrap CIs for Mixed ΔF1 |
| `v17_stability_plasticity.png` | Historical vs Recent F1 scatter |
| `v17_error_mechanism.png` | ΔFP/ΔFN decomposition F vs v1.0 |
| `v17_url_arc_closure.png` | Experiments A–G + post-experiment closure |

Evaluation figures also in `reports/final_model_evaluation/figures/`.

---

## 10. Next Development Tasks

1. **Dissertation integration** — Present Experiments A–G as adaptive-learning arc; Notebook 14 as separate endpoint evaluation chapter.
2. **Conservative claims** — "Improved forward-temporal generalization" yes; "production-ready" or "overall real-world F1" no.
3. **Email modality** — Continue `notebooks/emails/` track independently.
4. **Optional future work** — Production deployment evaluation, global-anchor gate, snapshot XGBoost (deferred per v16).
5. **No further URL adaptive experiments** — URL research arc closed at Experiment G; Notebook 14 closes endpoint comparison.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v14 | PPAW, Hard validation, Experiment D/E, DDAP |
| v15 | Experiment F external validation, DeepURLBench, Notebook 12 |
| v16 | Experiment G replay memory, STRONGLY SUPPORTED, Notebook 13, URL arc complete |
| **v17** | **Mixed-distribution design audit, Notebook 14 post-experiment evaluation, three-world endpoint comparison** |

Previous reports preserved: `docs/Project_Report_v16.md` / `.pdf`, and earlier versions.

---

## 12. Key Results Reference

### Bootstrap (B=2000, seed=42)

| Comparison | World | ΔF1 mean | 95% CI |
|------------|-------|----------|--------|
| F − v1.0 | Recent | +0.162 | [+0.159, +0.166] |
| F − v1.0 | Mixed | +0.158 | [+0.154, +0.162] |
| F − v1.0 | Historical | −0.012 | [−0.014, −0.010] |
| G − F | Recent | +0.023 | [+0.020, +0.025] |
| G − F | Mixed | +0.020 | [+0.017, +0.022] |

### Endpoint ranking

| World | Best model |
|-------|------------|
| Historical_Final | **v1.0** (0.924) |
| Recent_Final | **G counterfactual** (0.593) |
| Mixed_Final | **G counterfactual** (0.645) |

### Frozen dataset hashes

| Component | SHA-256 |
|-----------|---------|
| Historical_Final | `b3f1f81a9bedbf9e75e1230fc5a8155a3d7583619e4466aec7f4cc7c4a68f827` |
| Recent_Final | `aef8ca5b9caad10ea784bf33fb6956be8a5b4a22e64e69c0f289dda74240efed` |
| Mixed_Final | `74ae14e3bd7e71bb33fdd7b6a3898cda101f11b5f8fde4e69e0f44acccbe8f89` |

---

## 13. Images

PNG assets for this report live in `docs/report-figures/v17/` as separate files for dissertation insertion.

---

*End of Project Report v17.*
