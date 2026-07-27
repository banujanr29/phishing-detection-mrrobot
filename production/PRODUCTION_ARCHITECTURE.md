# Production Architecture — Adaptive Phishing Detection System

**Document version:** 2.1.0  
**Created:** 2026-07-27  
**Last updated:** 2026-07-27  
**Status:** Architecture source of truth for production development  
**Project:** Final Year Research — Adaptive Phishing Detection System

---

## 1. Purpose

This document defines how the **production web application** is built on top of the existing **research repository** without reorganizing or duplicating ML logic.

Goals:

1. Deliver URL phishing detection to users (email later).
2. Maintain a **multi-model production registry** with a single **Production ACTIVE** for normal inference.
3. Support **model comparison** and a **model-agnostic Adaptive Lab** without conflating roles.
4. Enable **real production adaptation** from verified user feedback — not demo-only learning.
5. Use **one shared adaptive methodology** for both production and demo runners (frozen §3A: O ∪ R_t ∪ M_t + DDAP).
6. Preserve scientific integrity across lineage, evaluation, and promotion.

Label key:

| Label | Meaning |
|-------|---------|
| **CURRENT** | Verified in the repository today |
| **DECIDED** | Accepted architecture decision |
| **PROPOSED** | Planned; not implemented |
| **OPEN** | Requires research/product decision |
| **DO NOT** | Explicitly prohibited |

---

## 2. Research vs Production Boundary

### 2.1 Research environment (unchanged)

> **CURRENT:** The following remain the research/experimental environment. Production **must not** reorganize, move, or rewrite these.

```
src/                    # feature_engineering, ml, email_pipeline
notebooks/              # URL + email research notebooks
datasets/               # Raw, processed, ML splits (bulk gitignored)
data/                   # final_evaluation parquets, experiment_h, etc.
models/                 # tuned/, deployed/, archive/ — research model store
reports/                # Experiment outputs, NB08/NB09/N14 artifacts
scripts/                # Experiment runners, bootstrap, freezes
tests/                  # Research unit tests
docs/                   # Research design documents
```

> **CURRENT:** Research experiments write to `models/deployed/` via `VersionManager`. This is **research authority during experiments**, not production authority.

### 2.2 Production environment

> **DECIDED:** Top-level `production/` boundary. Do not use repo-root `backend/` / `frontend/` placeholders (empty `.gitkeep` only).

```
production/
├── PRODUCTION_ARCHITECTURE.md
├── backend/                          # FastAPI (PROPOSED)
├── frontend/                         # React + TS + Vite (PROPOSED)
├── artifacts/
│   └── url/                          # Production model registry (PROPOSED)
│       ├── baseline-nb08/              # NB08 supervised reference
│       ├── v1.0/ … v1.9/             # Registered compatible adaptive versions
│       └── current.json              # Production ACTIVE pointer only
├── storage/
│   ├── adaptive/
│   │   └── url/
│   │       ├── production/           # Real verified feedback adaptive data
│   │       └── demo/                 # Demo batches + session outputs
│   └── evaluation/                   # Optional frozen eval parquet copies
├── config/
├── scripts/                          # Bootstrap, promotion, demo reset
└── docs/
```

> **DO NOT:** Move `src/` into `production/`, duplicate ML logic, or train from API routes.

---

## 3. Current Research Capabilities

### 3.1 URL pipeline

| Stage | Location | Status |
|-------|----------|--------|
| FE v2 (18 features) | `src/feature_engineering/` | **CURRENT** — `fe_v2_canonical` |
| ML splits | `datasets/ml/{train,validation,test}.csv` | **CURRENT** — gitignored bulk |
| Supervised champion | `models/tuned/XGBoost/model_bundle.joblib` | **CURRENT** — XGBoost, no scaling |
| NB08 test eval | `reports/evaluation/evaluation_metrics.json` | **CURRENT** — test F1 ≈ 0.924 |
| Adaptive orchestration | `src/ml/adaptive/adaptive_pipeline.py` | **CURRENT** |
| Research deployed | `models/deployed/current_model.joblib` | **CURRENT** — metadata v1.9 |
| DDAP promotion logic | `src/ml/adaptive/ddap.py` | **CURRENT** — standalone functions |
| N14 three-metric eval | `src/ml/final_model_evaluation.py` | **CURRENT** — reporting only |

### 3.2 Adaptive learning modules

| Component | Module | Notes |
|-----------|--------|-------|
| Cycle orchestration | `AdaptiveLearningPipeline` | Drift → retrain → promote |
| Default promotion | `ModelComparator` | **Validation F1 only** |
| DDAP promotion | `ddap_promotion_decision` | Historical + Recent F1 |
| Versioning | `VersionManager` | Writes `models/deployed/` |
| Prediction log | `PredictionLogger` | In-memory |
| Adaptive dataset | `AdaptiveDatasetManager` | In-memory |
| Sliding window | `SlidingWindowManager` | **500** samples — **monitoring only** |
| RWR | `rwr.py` | Recent window R_t (Exp D/F/G) |
| Replay memory | `replay_memory.py` | SCR selection M_t (Exp G) |
| Drift | `DriftDetector` | PSI ∧ KS ∧ performance |

> **CURRENT critical gap:** `evaluate_adaptive_cycle()` uses **`ModelComparator`**, not DDAP. Deployed v1.9 metadata cites **DDAP** promotion from Experiment E scripts — a different code path than the default pipeline cycle.

### 3.3 Available research model metadata (git-tracked)

> **CURRENT:** The following metadata exists in the repository. Model `.joblib` binaries are **gitignored** but may exist locally.

| Identifier | Research path | Role (inferred) | Notes |
|------------|---------------|-----------------|-------|
| NB08 baseline | `models/tuned/XGBoost/model_bundle.json` | Supervised champion | `role: notebook07_champion`, train n=850,868 |
| Adaptive v1.0 | `models/archive/metadata_v1.0.json` | Bootstrap deploy | From champion; `adaptive_sample_count: 0` |
| Adaptive v1.1–v1.8 | `models/archive/metadata_v1.1.json` … `v1.8.json` | DDAP promotions | `previous_version` chain; DDAP eval IDs |
| Adaptive v1.9 | `models/deployed/metadata.json` | Latest research deploy | ACTIVE target for production bootstrap |

> **CURRENT lineage limitation:** All archive metadata shows `adaptive_sample_count: 0`, while `training_size` increases monotonically (850,868 → 879,868). **Batch/sample IDs are not recorded.** Lineage is **version chain + cumulative counts only**, not batch-level proof.

---

## 3A. Final URL Adaptive Methodology (Research-Frozen)

> **DECIDED (v2.1.0):** Subject to repository verification below, the **final URL adaptive-training methodology** validated in Experiments E/F/G/H is frozen as the **production target**. Research code defaults (e.g. `ENABLE_PPAW=True`, `ENABLE_RWR=False` in `config.py`) reflect older Notebook 09 protocol — **production must implement the frozen stack**, not silent research defaults.

### 3A.1 Frozen training composition

```text
T_t = O_full ∪ R_t ∪ M_t
```

| Symbol | Definition | Frozen size / rule |
|--------|------------|-------------------|
| **O_full** | Immutable historical baseline (`datasets/ml/train.csv`) | **850,868** rows (NB07 champion metadata) |
| **R_t** | Recent eligible adaptive window (RWR) | Up to **W = 10,000** rows |
| **M_t** | Replay memory from older eligible adaptive history | Up to **M = 5,000** rows |

**Candidate training path:**

```text
O_full + R_t + M_t  →  Fresh XGBoost  →  Candidate  →  DDAP  →  ACCEPT / REJECT
```

### 3A.2 Frozen methodology flags

| Flag | Value | Research source |
|------|-------|-----------------|
| Monitoring / cycle window | **500** verified samples | `WINDOW_SIZE`; Exp F/G protocol |
| RWR | **YES** | Exp F/G; `RWR_WINDOW_SIZE=10_000` |
| Replay | **YES** | Exp G full; SCR selection |
| Replay size **M** | **5,000** | `reports/experiment_g/full/experiment_summary.json` |
| Replay strategy | **SCR** (Stratified Chronological Reservoir) | `src/ml/adaptive/replay_memory.py` |
| Replay seed | **42** | Exp G protocol + `select_stratified_replay_memory` default |
| PPAW | **NO** | Exp C rejected; Exp F/G `ppaw_enabled: false` |
| DDAP promotion | **YES** | Exp E/F/G |
| DDAP δ (stability tolerance) | **0.004945** | Exp E development; unchanged in F/G |
| DDAP recent holdout **H** | **500** | `DDAP_RECENT_HOLDOUT_SIZE`; Exp F/G protocol |
| Fresh retraining | **YES** (from scratch) | Exp G `xgb_train_from_scratch: true` |
| Model | **XGBoost** | NB07 FE v2 champion family |
| Feature contract | **FE v2** (`fe_v2_canonical`) | All URL adaptive experiments |
| Decision threshold | **0.5** | Exp F/G protocol |
| Reduced baseline | **NOT production default** | Exp H — see §3A.6 |
| Mixed F1 promotion gate | **NO** (reporting only) | N14 design; DDAP is promotion |

> **CURRENT vs PROPOSED:** Experiments E–G **validated** this stack in research runners. The shared production engine (**PROPOSED**, Phase 7+) must reproduce it; `AdaptiveLearningPipeline.evaluate_adaptive_cycle()` **does not** implement it today.

### 3A.3 Component purposes

| Component | Purpose |
|-----------|---------|
| **500-sample window** | Cycle cadence, drift/performance monitoring, trigger evaluation — **not** the full retraining corpus |
| **Cumulative adaptive store** | Retain all eligible verified adaptive samples over time |
| **RWR (R_t)** | Bound recent adaptive focus for candidate training |
| **Replay (M_t)** | Preserve useful **older adaptive knowledge** outside R_t without full cumulative retraining |
| **O_full** | Stable historical baseline; immutable |
| **Fresh XGBoost** | Retrain candidate from scratch each triggered cycle |
| **DDAP** | Promotion guard: recent improvement + historical stability |
| **N14 metrics** | Final model **reporting** only (Historical / Recent / Mixed F1) |

### 3A.4 Critical distinction: four different window concepts

```text
500-sample monitoring window   ≠   R_t (≤10,000 training window)
                              ≠   M_t (≤5,000 replay)
                              ≠   O_full (850,868 historical baseline)
```

| Concept | Size | Role |
|---------|------|------|
| **A. Monitoring / cycle window** | 500 verified | Drift detection, current-model evaluation, cycle readiness |
| **B. Cumulative adaptive store** | Unbounded over time | All eligible verified adaptive history retained |
| **C. Recent adaptive training window R_t** | ≤ 10,000 eligible | Candidate retraining — last eligible adaptive rows |
| **D. Replay memory M_t** | ≤ 5,000 eligible | Candidate retraining — subset of older eligible adaptive rows outside R_t |
| **E. Historical baseline O_full** | 850,868 | Immutable training baseline |

Early cycles: **R_t < 10,000** and **M_t = 0** until eligible adaptive history exceeds W.

### 3A.5 Adaptive data lifecycle (research-validated design)

```mermaid
flowchart TD
    VS[New verified samples] --> CAS[Cumulative Adaptive Store]
    CAS --> W500[Latest 500 → monitoring / drift]
    CAS --> RT[R_t ≤ 10,000 eligible recent]
    CAS --> AOLD[A_old = eligible history \ R_t]
    AOLD --> SCR[SCR replay selection seed=42]
    SCR --> MT[M_t ≤ 5,000]
    RT --> TRAIN[Candidate training corpus]
    MT --> TRAIN
    OF[O_full 850,868] --> TRAIN
    TRAIN --> XGB[Fresh XGBoost candidate]
    XGB --> DDAP[DDAP evaluation]
    DDAP --> DEC[ACCEPT / REJECT]
```

Holdout rows, frozen evaluation data, and lineage exclusions must be removed from the eligible set **before** R_t / M_t construction (DDAP holdout pattern from Exp F/G).

### 3A.6 What replay solves — and what it does not

**Problem A — Historical baseline dilution:** O_full is very large relative to incoming adaptive samples. Investigated via PPAW (Exp C), reduced baseline (Exp H), and related balance approaches. **Replay is NOT primarily intended to solve Problem A.**

**Problem B — Adaptive-memory forgetting:** RWR intentionally drops older adaptive samples from training once cumulative eligible history exceeds W:

```text
A_old,t = A_elig(t) \ R_t
M_t ⊆ A_old,t
T_t = O_full ∪ R_t ∪ M_t
```

Experiment G found replay **STRONGLY SUPPORTED** for preserving patterns that fell outside R_t but were reintroduced via M_t (see §3A.7).

**Reduced baseline (Exp H):** H-Adaptive performed strongly, but reducing O changes class prevalence as well as size — attribution is confounded. N14-compatible endpoint comparison (`reports/experiment_h/endpoint_comparison.csv`) shows G and H-Adaptive approximately tied:

| Model | Historical F1 | Recent F1 | Mixed F1 |
|-------|---------------|-----------|----------|
| **G** (full O + RWR + replay) | 0.905 | 0.593 | 0.645 |
| **H-Adaptive** (reduced O) | 0.907 | 0.594 | 0.647 |

Reduced baseline remains a **research finding / future optimization question**, not the production default.

### 3A.7 Experiment G evidence (repository-verified)

Direct coupled counterfactual **G vs F** on the DeepURLBench frozen stream (`reports/experiment_g/full/`):

| Metric | Verified value |
|--------|----------------|
| F retraining corpus | `O ∪ latest W=10,000` |
| G retraining corpus | `O ∪ latest W=10,000 ∪ replay M=5,000 from A_old` |
| Mean ΔRecent F1 (G − F) | **+0.0205** (`0.020543903743492034`) |
| 95% bootstrap CI | **[+0.0155, +0.0254]** |
| G wins / ties / losses (block outcomes) | **69 / 1 / 8** |
| Verdict | **STRONGLY SUPPORTED** |
| C2 replay-only weighted ΔF1 | **+0.041** (`0.04101476710025309`) |

C2 (`C2_replay_only`) supports the intended mechanism: replay improved holdout rows whose FE vectors appeared only in M_t, not in R_t.

**Protocol nuance:** Experiment G ran as a **coupled F-vs-G counterfactual** (`experiment_type: coupled_f_vs_g_counterfactual`). **F-candidates** were eligible for DDAP deployment; **G-candidates** were trained and evaluated in parallel to isolate replay as the sole training-composition difference. Promotion counts and deployment lineage follow F; replay evidence comes from paired G−F candidate metrics.

**PPAW rejection (Exp C):** Hard validation 10k — mean candidate F1 PPAW **0.904** vs matched Exp A **0.917**; paired ΔF1 **−0.0135** (`reports/experiment_c/hard_validation_10k/comparison_tables.csv`). PPAW excluded from F/G/H validated protocol.

### 3A.8 Methodology progression (Experiments A–H)

```text
Initial cumulative adaptive (A/B)
        ↓
PPAW explored (C) → rejected
        ↓
RWR introduced (D) → adopted in F/G
        ↓
DDAP introduced (E) → adopted in F/G
        ↓
Replay evaluated (G) → STRONGLY SUPPORTED
        ↓
Reduced baseline explored (H) → not adopted (confounded / no clear endpoint superiority)
        ↓
FINAL PRODUCTION TARGET:
Full O + RWR + Replay + DDAP
```

---

## 4. Production Goals

1. **Multi-model registry** — baseline reference + compatible adaptive versions loadable for comparison and lab.
2. **Single Production ACTIVE** — normal URL scanner always uses `current.json`.
3. **Model-agnostic Adaptive Lab** — start from any registered compatible model.
4. **Production ACTIVE ≠ Session ACTIVE** — demo never changes production pointer.
5. **Shared adaptive engine** — one methodology; two runners (production + demo).
6. **Real production adaptation** — verified user feedback eventually drives production cycles.
7. **Honest evaluation UI** — distinguish DDAP promotion metrics from N14 reporting metrics.

---

## 5. Production Directory Architecture

See §2.2. Packaging:

> **DECIDED (O7):** Use **editable package installation** / proper package discovery for `src/`. Do **not** rely on scattered manual `PYTHONPATH` hacks.

> **PROPOSED:** Root `pyproject.toml` with `packages = ["src"]` — exact configuration determined in Phase 1 after inspecting package layout.

> **DECIDED:** Production imports `from src.feature_engineering import extract_features_single` and adaptive modules via thin adapters — never copies.

---

## 6. Research → Production Dependency Rules

```mermaid
flowchart TB
    subgraph Research["Research (unchanged)"]
        SRC[src/]
        RM[models/ research]
        RP[reports/]
    end

    subgraph Production["production/"]
        ADP[adapters/]
        CORE[shared adaptive engine]
        REG[artifacts/url/]
        STOR[storage/]
    end

    SRC --> ADP
    ADP --> CORE
    RM -.->|explicit registration| REG
    RP -.->|read-only| Production
    CORE --> STOR
```

| Rule | Status |
|------|--------|
| Import FE v2 from `src/feature_engineering` | **DECIDED** |
| Shared adaptive core wraps `src/ml/adaptive` | **DECIDED** |
| Copy feature extractors | **DO NOT** |
| Auto-sync research `models/deployed/` → production ACTIVE | **DO NOT** |
| Demo session writes to production `current.json` | **DO NOT** |
| Promote demo session models to production registry | **DO NOT** (FYP default) |

---

## 7. URL Inference Contract

### 7.1 Normal detection flow

> **DECIDED:** Normal URL scanning **always** resolves the model via `production/artifacts/url/current.json` → **Production ACTIVE**. No user-facing model dropdown.

```mermaid
sequenceDiagram
    participant UI as URL Scanner
    participant API as FastAPI
    participant DS as DetectionService
    participant UIS as UrlInferenceService
    participant REG as Model Registry
    participant FE as src.feature_engineering

    UI->>API: POST /api/v1/detect/url
    API->>DS: detect_url(url)
    DS->>REG: load Production ACTIVE
    DS->>UIS: predict(url, active_model)
    UIS->>FE: extract_features_single
    UIS-->>DS: prediction + probability
    DS->>DS: persist detection
    API-->>UI: response
```

> **DECIDED (O1):** Initial Production ACTIVE = **v1.9** (after artifact verification during Phase 1 bootstrap).

> **CURRENT building blocks:** `validate_url`, `normalize_url`, `extract_features_single`, `MODEL_FEATURE_COLUMNS`, XGBoost `predict_proba`, threshold **0.5**.

### 7.2 Comparison inference (separate)

> **DECIDED:** Model comparison loads **two or more registered compatible models** for the same URL. Used only in research/system views — **not** for normal detection.

> **DO NOT:** Claim a prediction change is an improvement without verified ground truth.

---

## 8. Feature Engineering Contract

> **CURRENT (frozen):**

| Field | Value |
|-------|-------|
| Contract | `fe_v2_canonical` |
| Matrix version | `v2` |
| Catalog version | `2.0.0` |
| Features | 18 (`APPROVED_MODEL_FEATURES`) |
| Scaling | None for XGBoost URL models |
| Canonicalization | `normalize_url()` before extractors |

> **DECIDED:** Manifest `adaptive_compatible: true` requires exact match to above contract and feature order.

> **DO NOT:** Load FE v1 artifacts (`models/archive/fe_v1/`) as production-compatible.

---

## 9. Production Model Registry

### 9.1 Multi-model registry

> **DECIDED:** Production registry holds **multiple registered compatible models**. Only one is **Production ACTIVE** at a time.

```
production/artifacts/url/
├── baseline-nb08/
│   ├── model.joblib
│   └── manifest.json
├── v1.0/
├── v1.1/
│   …
├── v1.9/
│   ├── model.joblib
│   └── manifest.json
└── current.json          → { "active_version": "v1.9" }
```

> **DECIDED (O1):** Bootstrap registers:
> - **`baseline-nb08`** — NB08 supervised champion as **BASELINE / REFERENCE**
> - **`v1.0`–`v1.9`** — compatible adaptive versions where research artifacts exist
> - **`current.json`** → **v1.9** initially

> **PROPOSED:** Phase 1 copies joblib + manifest from research paths. Versions without local joblib are metadata-only until artifacts are supplied.

### 9.2 Model role vs registry state

> **DECIDED:** Distinguish **role** (what the model represents) from **state** (how production uses it).

**Role** (`model_role`):

| Role | Meaning | Example |
|------|---------|---------|
| `BASELINE` | Supervised NB08 champion; no adaptive training history | `baseline-nb08` |
| `ADAPTIVE` | Model in adaptive deployment lineage | `v1.0`–`v1.9` |

**State** (`registry_state`):

| State | Meaning |
|-------|---------|
| `ACTIVE` | Production ACTIVE — used by normal URL scanner |
| `REFERENCE` | Loadable for comparison / lab starting point; not ACTIVE |
| `ARCHIVED` | Superseded registered version; loadable read-only |
| `CANDIDATE` | Transient post-cycle artifact awaiting operational promotion |

> **Important:** **Loadable ≠ ACTIVE.** A model may be `REFERENCE` or `ARCHIVED` and still load for comparison or Adaptive Lab.

Example:

| Model ID | Role | State |
|----------|------|-------|
| `baseline-nb08` | BASELINE | REFERENCE |
| `v1.5` | ADAPTIVE | ARCHIVED |
| `v1.9` | ADAPTIVE | ACTIVE |

### 9.3 Manifest schema

> **PROPOSED:** Minimum manifest fields (no filler):

```json
{
  "model_id": "v1.9",
  "model_version": "v1.9",
  "model_role": "ADAPTIVE",
  "registry_state": "ACTIVE",
  "model_family": "XGBoost",
  "feature_engineering_contract": "fe_v2_canonical",
  "feature_matrix_version": "v2",
  "catalog_version": "2.0.0",
  "feature_columns": ["url_length", "..."],
  "expected_feature_count": 18,
  "threshold": 0.5,
  "uses_scaling": false,
  "adaptive_compatible": true,
  "artifact_sha256": "...",
  "artifact_path": "model.joblib",
  "parent_model_id": "v1.8",
  "source_research_artifact": "models/deployed/current_model.joblib",
  "source_research_metadata": "models/deployed/metadata.json",
  "promotion_rule": "ddap",
  "promotion_timestamp_utc": "...",
  "training_lineage": {
    "baseline_train_sha256": "...",
    "training_size": 879868,
    "base_training_sample_count": 879868,
    "adaptive_sample_count_reported": 0,
    "consumed_batch_ids": [],
    "consumed_training_run_ids": []
  },
  "evaluation_snapshot": {
    "ddap_historical_f1": null,
    "ddap_recent_f1": null,
    "n14_historical_final_f1": null,
    "n14_recent_final_f1": null,
    "n14_mixed_final_f1": null
  }
}
```

**Methodology field placement (do not duplicate everything in manifest):**

| Field group | Belongs in | Examples |
|-------------|------------|----------|
| Immutable model identity | **Model manifest** | model_id, FE contract, threshold, parent_model_id, artifact SHA |
| Frozen methodology flags (summary) | **Model manifest** (optional snapshot) | `adaptive_method: { rwr_enabled, replay_enabled, promotion_method: DDAP }` |
| Per-cycle composition counts | **Adaptive cycle record** | R_t/M_t row counts, holdout excluded, replay audit |
| Full membership lists | **Parquet exports** (§28) | recent/replay/holdout membership parquets |
| Replay audit detail | **Training run record** | replay_seed, SCR version, old_pool_count, strategy |
| Runtime config overrides | **Environment config** | storage paths, not duplicated per model |

> **PROPOSED optional manifest block** (summary only — authoritative detail in training run + cycle):

```json
"adaptive_method": {
  "rwr_enabled": true,
  "rwr_window": 10000,
  "replay_enabled": true,
  "replay_size": 5000,
  "replay_strategy": "SCR",
  "ppaw_enabled": false,
  "promotion_method": "DDAP"
}
```

**Compatibility rules (loader must enforce):**

| Condition | Result |
|-----------|--------|
| FE v2 XGBoost, 18 features, matching order, `adaptive_compatible: true` | Loadable |
| FE v1 / LightGBM archived bundle | **Reject** |
| Unregistered experiment artifact | **Reject** |
| Feature order mismatch | **Reject** |
| Missing manifest | **Reject** |

> **CURRENT:** Research metadata lacks `consumed_batch_ids`. Production **must populate this field for models it trains**; imported historical models carry **partial lineage only** (see §28).

### 9.4 Model loader

> **PROPOSED:** `ModelRegistryService`:
> - `get_production_active()` — for URL scanner
> - `get_registered(model_id)` — for comparison / lab
> - `list_compatible(adaptive_lab=True)` — filtered by manifest
> - Validates manifest + SHA256 before every load

---

## 10. Model Promotion Lifecycle

### 10.1 Layers of promotion

> **DECIDED:** Separate three concepts:

| Layer | Question | Mechanism |
|-------|----------|-----------|
| **1. Algorithmic acceptance** | Does candidate meet DDAP performance requirements? | `ddap_promotion_decision` |
| **2. Operational promotion (production)** | Should an accepted candidate become Production ACTIVE? | **OPEN (O8)** — explicit approval vs automatic |
| **3. Session promotion (demo)** | Does accepted candidate become Session ACTIVE? | Demo runner only; never touches `current.json` |

```mermaid
flowchart TD
    C[Candidate trained] --> DDAP{DDAP pass?}
    DDAP -->|No| REJ[Reject candidate]
    DDAP -->|Yes| OP{Operational promotion?}
    OP -->|Production path| REG[Write production/artifacts/url/vX/]
    REG --> CUR[Update current.json atomically]
    OP -->|Demo path| SESS[Write session/models/demo-vN/]
    SESS --> SA[Update Session ACTIVE only]
```

> **DO NOT:** Confuse DDAP pass with automatic Production ACTIVE update without an explicit policy decision.

> **OPEN (O8):** Should a DDAP-passing **real production** candidate automatically become ACTIVE, or require explicit operational approval?

---

## 11. Detection Lifecycle

> **PROPOSED `detections` fields:** `id`, `input_type=url`, `url_raw`, `url_normalized`, `prediction_label`, `probability`, `confidence`, `model_id`, `model_version`, FE contract/version, `features_json` (optional), `created_at`, `source=user_scan|adaptive_lab|adaptive_production`.

---

## 12. User Feedback Lifecycle

```mermaid
flowchart TD
    D[Detection] --> F[User feedback]
    F --> P[PENDING]
    P --> V{Verification}
    V -->|Accept| VR[VERIFIED]
    V -->|Reject| RJ[REJECTED]
    VR --> PP[Production Adaptive Pool]
    RJ --> X[Excluded from training]
```

> **DECIDED:** Preserve separately: `model_prediction`, `model_probability`, `user_label`, `verified_label`, `verification_status`, `model_id` at detection time, timestamps.

> **DO NOT:** Treat user label as ground truth. **DO NOT:** Write feedback directly to `train.csv`.

---

## 13. Label Verification

> **PROPOSED:** Verification methods: `manual`, `demo_ground_truth`, `trusted_feed`. Only `VERIFIED` rows enter adaptive pools.

---

## 14. Adaptive Data Architecture

### 14.1 Three distinct sources

> **DECIDED:** Never silently mix.

| Source tag | Origin | Storage | Purpose |
|------------|--------|---------|---------|
| `RESEARCH` | NB09, Experiments A–H | `reports/`, `models/`, `data/` (read-only) | Historical evidence, methodology |
| `DEMO` | Prepared demo batches | `production/storage/adaptive/url/demo/` | Adaptive Lab reproducibility |
| `PRODUCTION` | Verified app feedback | `production/storage/adaptive/url/production/` | Real adaptation |

### 14.2 Storage layout

```
production/storage/adaptive/url/
├── production/
│   ├── incoming/
│   ├── verified/
│   ├── batches/
│   ├── cycles/
│   └── exports/
└── demo/
    ├── prepared_batches/
    ├── sessions/{session_id}/
    │   ├── cycles/
    │   └── models/              # Session candidates only — NOT production registry
    └── cycle_outputs/
```

> **DO NOT:** Store research adaptive data under production paths. **DO NOT:** Mix demo and production parquets.

### 14.3 Immutable baseline

> **CURRENT:** `datasets/ml/train.csv` — frozen **O_full** (**850,868** rows per NB07 champion metadata).  
> **DO NOT:** Append user feedback or adaptive samples to baseline CSVs.

### 14.4 Cumulative adaptive store vs training slices

> **DECIDED:** Production and demo runners **must retain** the full cumulative eligible adaptive history even when candidate training uses only **R_t** and **M_t** subsets.

| Store | Scope | Used for |
|-------|-------|----------|
| Cumulative adaptive store | All eligible verified samples for environment/session | Lineage, replay pool, future cycles |
| Monitoring window (500) | Latest 500 verified | Drift / performance / cycle readiness |
| R_t | Latest ≤10,000 eligible | Candidate training |
| M_t | ≤5,000 from `A_old = eligible \ R_t` | Candidate training |

Replay scope default: **current adaptive environment/session only** — demo replay must not pull from production feedback, unrelated research adaptive data, or another demo session unless explicitly designed and justified.

---

## 15. Adaptive Cycle Definition

### 15.1 What one cycle means

> **CURRENT:** `AdaptiveLearningPipeline.evaluate_adaptive_cycle()`:
1. Requires sliding window **full** (500 verified samples) — else returns `"Window not full"`, no retrain
2. Evaluates PSI ∧ KS ∧ performance (conjunctive drift)
3. If **no drift** → record cycle, **no retraining**, model unchanged
4. If drift → retrain candidate → promotion decision

> **DECIDED:**  
> - **500 verified samples = monitoring / cycle window READY** — not automatic retraining  
> - **500 samples ≠ candidate retraining corpus** (retraining uses O_full + R_t + M_t per §3A)  
> - **Adaptive cycle ≠ guaranteed retraining**  
> - **500 samples ≠ automatic model update**

### 15.2 Readiness vs execution vs promotion

| Stage | Meaning |
|-------|---------|
| Window accumulating | `< 500` verified production samples |
| Window READY | `500` verified samples; cycle *may* be executed |
| Cycle executed | Drift evaluated; may or may not retrain |
| DDAP pass | Candidate meets algorithmic criteria |
| Operational promotion | Production ACTIVE may change (**OPEN O8**) |

> **DECIDED:** For FYP, reaching 500 samples does **not** silently retrain or promote. Explicit **Run Production Adaptive Cycle** (or scheduled job) executes the cycle.

---

## 16. Shared Adaptive Engine

### 16.1 Architecture decision

> **DECIDED:** **One shared URL adaptive methodology** — not separate algorithms for lab vs production. Both runners use the **frozen stack in §3A**.

```mermaid
flowchart TB
    subgraph Engine["Shared URL Adaptive Engine (PROPOSED)"]
        W500[500-sample monitoring window]
        DRIFT[PSI ∧ KS ∧ performance trigger]
        ELIG[Eligible adaptive history minus holdout]
        RWR[RWR → R_t ≤ 10,000]
        REPLAY[Replay SCR → M_t ≤ 5,000]
        OFULL[O_full 850,868]
        XGB[Fresh XGBoost candidate training]
        DDAP[DDAP candidate evaluation]
        W500 --> DRIFT
        DRIFT --> ELIG
        ELIG --> RWR
        ELIG --> REPLAY
        RWR --> XGB
        REPLAY --> XGB
        OFULL --> XGB
        XGB --> DDAP
        DDAP --> DECIDE[Accept / Reject]
    end

    subgraph Runners["Runners — orchestration only"]
        PR[Production Runner]
        DR[Demo Runner]
    end

    PR -->|verified PRODUCTION samples| Engine
    DR -->|DEMO session samples| Engine

    PR --> PA[Production ACTIVE artifact]
    DR --> SA[Session ACTIVE artifact]

    Engine -.->|wraps| SRC[src/ml/adaptive/*]
```

**Shared (same code path):**
- 500-sample **monitoring** window (drift / cycle readiness)
- Current-model evaluation on monitoring window
- Drift calculation (conjunctive PSI ∧ KS ∧ performance)
- Eligible adaptive history construction (holdout / leakage exclusions)
- **RWR:** R_t ≤ 10,000 from eligible recent adaptive rows
- **Replay:** M_t ≤ 5,000 via SCR from older eligible adaptive rows (`A_old`)
- **O_full** baseline (read-only `train.csv`, 850,868 rows)
- **PPAW disabled** (frozen methodology — not `ENABLE_PPAW=True` research default)
- **Fresh XGBoost** candidate training (`RetrainingEngine` from scratch)
- **DDAP** candidate evaluation and promotion decision
- Cycle composition persistence (membership manifests — §28)

**Different (runners only):**
- Data source (`PRODUCTION` vs `DEMO` / session)
- Cumulative adaptive store partition (never cross-mix)
- Replay pool scope (session/environment scoped)
- Model artifact target (production registry vs session storage)
- Whether `current.json` may change (production only, via operational promotion)
- Lineage / batch eligibility rules

```mermaid
flowchart LR
    W500[500 window] -->|monitoring| MON[Drift / cycle readiness]
    RWR[RWR R_t] -->|training| TR[Recent adaptive focus]
    REP[Replay M_t] -->|training| MEM[Older adaptive memory]
    DDAP[DDAP] -->|promotion| GUARD[Adaptation / retention guard]
    N14[N14] -->|reporting| RPT[Final model reporting]
```

### 16.2 Repository compatibility assessment

> **CURRENT findings (Critical Review §Appendix B):**

| Question | Answer |
|----------|--------|
| Can existing pipeline be one shared core? | **Yes, with adapters** — wrap `AdaptiveLearningPipeline`, `RetrainingEngine`, `ddap.py` |
| Research-specific paths? | **Yes** — `VersionManager` defaults to `models/deployed/`; `nb09_experiment` hardcodes report paths; inject paths via constructor/config |
| Global state mutation risk? | **Yes** — `VersionManager.promote_candidate` writes filesystem atomically to `deployed_dir`. Demo **must** use isolated `deployed_dir` under session storage |
| Default cycle uses DDAP? | **No** — uses `ModelComparator` (validation F1 only). **High-risk:** production must **never** inherit this default now that DDAP + RWR + replay are frozen (§3A) |
| DDAP reusable? | **Yes** — `evaluate_dual_distribution`, `ddap_promotion_decision` are standalone |
| RWR + replay reusable? | **Yes** — `src/ml/adaptive/rwr.py`, `src/ml/adaptive/replay_memory.py` (Exp G SCR) |

> **PROPOSED adapter responsibilities:**
1. Inject `VersionManager(deployed_dir=session_or_production_path)`
2. **Replace** default `ModelComparator` promotion with **DDAP** (`ddap_promotion_decision`) — mandatory for frozen methodology
3. Build training corpus as **O_full ∪ R_t ∪ M_t** via `build_rwr_and_replay_frames` — not full cumulative adaptive union
4. Set **PPAW off**, **RWR on**, **replay on** with SCR seed 42, M=5000, W=10000
5. Never call research `VersionManager` default paths from demo runner
6. Persist cycle composition membership (§28) for reproducibility

### 16.3 Conceptual input/output contract

**AdaptiveCycleInput** (conceptual):

| Field | Description |
|-------|-------------|
| `starting_model_id` | Registered model or session model |
| `verified_samples` | Batch dataframe / parquet reference |
| `source` | `PRODUCTION` \| `DEMO` |
| `baseline_train_path` | Read-only `train.csv` |
| `validation_df` / holdout config | DDAP worlds |
| `cycle_config` | Window=500, RWR W=10k, replay M=5k, SCR seed, PPAW=false, DDAP δ/H |
| `lineage_context` | Prior consumed batch IDs |

**AdaptiveCycleResult** (conceptual — map from `AdaptivePipelineStatus` + extensions):

| Field | Maps from |
|-------|-----------|
| `cycle_id` | Production UUID |
| `starting_model_id` | Input |
| `batch_id`, `sample_count` | Input |
| `pre_adaptation_metrics` | Batch scoring pass (**PROPOSED** — not in default cycle JSON) |
| `drift_metrics`, `drift_detected` | `status.psi_summary`, `ks_summary`, `performance_summary` |
| `retraining_triggered` | `status.retraining_triggered` |
| `training_composition` | O_full count, R_t count, M_t count, holdout excluded, total rows (**required** for lab UI) |
| `candidate_model_ref` | Session or candidate artifact path |
| `ddap_historical`, `ddap_recent` | From `evaluate_dual_distribution` |
| `candidate_accepted` | DDAP `promoted` |
| `rejection_reason` | DDAP / comparator reason |
| `n14_metrics` | Optional post-hoc via evaluation service |
| `resulting_model_id` | Session or production candidate |

> **PROPOSED instrumentation not in research notebooks:** Pre-cycle batch evaluation parquet, per-sample progress events, explicit batch lineage recording.

---

## 17. Adaptive Trigger / Drift Detection

> **CURRENT:** PSI ∧ KS ∧ performance; window=500; thresholds in `src/ml/adaptive/config.py`.

> **DECIDED:** Shared engine uses same conjunctive rule for production and demo unless a future research amendment documents a variant.

---

## 18. Training Dataset Composition

> **DECIDED (v2.1.0):** Candidate retraining corpus is **not** `O_full ∪ entire cumulative adaptive store`. Frozen methodology (§3A):

```text
T_t = O_full ∪ R_t ∪ M_t
```

| Component | Source | Production rule |
|-----------|--------|-----------------|
| **O_full** | Read-only `datasets/ml/train.csv` | **850,868** rows — full historical baseline; not reduced (Exp H not adopted) |
| **R_t** | Latest eligible adaptive rows (insertion order) | ≤ **10,000** (`RWR_WINDOW_SIZE`) |
| **M_t** | `A_old,t = A_elig(t) \ R_t` via SCR | ≤ **5,000**; seed **42**; implementation: `src/ml/adaptive/replay_memory.py` |

> **CURRENT research default (NOT production):** `RetrainingEngine` with `original_training_df ∪ adaptive_dataset` and `ENABLE_PPAW=True` in `config.py` reflects Notebook 09 / Experiment A path. Production engine **must override**.

### 18.1 Replay selection (architecture-level)

Research implementation: **Stratified Chronological Reservoir (SCR)** in `select_stratified_replay_memory` / `build_rwr_and_replay_frames`.

| Aspect | Behavior |
|--------|----------|
| Source pool | Older eligible adaptive rows outside R_t (`A_old,t`) |
| Eligibility | Verified; not in DDAP holdout; not frozen eval; environment/session scoped |
| Class stratification | Floor allocation by class prevalence + remainder distribution |
| Chronological / reservoir | Deterministic reservoir sampling in chronological index order |
| Determinism | Base seed **42** + per-(train_end, class) derived seeds |
| Overlap guard | Runtime check: R_t ∩ M_t = ∅ on `prediction_id` |

Do not duplicate algorithm code here — reference `src/ml/adaptive/replay_memory.py`.

### 18.2 Candidate training

> **DECIDED:** Fresh **XGBoost** from scratch each retrain (Exp G `xgb_train_from_scratch: true`). Threshold **0.5**. FE v2 feature contract unchanged.

```mermaid
flowchart TD
    OF[O_full 850,868] --> TRAIN[Training matrix]
    RT[R_t ≤ 10,000] --> TRAIN
    MT[M_t ≤ 5,000] --> TRAIN
    TRAIN --> XGB[Fresh XGBoost fit]
    XGB --> CAND[Candidate model]
    CAND --> DDAP[DDAP evaluation]
    DDAP --> ACC[Accept / Reject]
```

---

## 19. Evaluation Dataset Separation

| Category | Paths | Use |
|----------|-------|-----|
| Training | `train.csv`, verified adaptive batches | Retraining only |
| DDAP historical | `validation.csv` (CURRENT) | Promotion stability |
| DDAP recent | Holdout partition of stream/batch | Promotion plasticity |
| N14 historical final | `data/final_evaluation/historical_final_test.parquet` | Reporting |
| N14 recent final | `data/final_evaluation/recent_final_test.parquet` | Reporting |
| N14 mixed final | `data/final_evaluation/mixed_final_test.parquet` | Reporting |

> **DO NOT:** Use N14 parquets for DDAP promotion without explicit methodology amendment.  
> **DO NOT:** Train on evaluation samples.

---

## 20. Historical / Recent / Mixed F1

### 20.1 Promotion (DDAP) vs reporting (N14)

> **DECIDED:** Frontend **must visually separate**:

**Promotion evaluation (DDAP):**
- DDAP Historical F1 — **CURRENT:** scored on `validation.csv` (Exp F/G)
- DDAP Recent F1 — **CURRENT:** scored on reserved holdout window (**H = 500**)
- DDAP stability tolerance **δ = 0.004945** (frozen from Exp E; unchanged in F/G)
- DDAP decision — recent improvement + historical stability:  
  `candidate_recent_F1 > deployed_recent_F1 AND candidate_historical_F1 ≥ deployed_historical_F1 − δ`

> **DO NOT confuse:** DDAP Historical F1 (validation.csv) with **N14 Historical Final F1** (`historical_final_test.parquet`) — different datasets and purposes.

**Model reporting (N14):**
- Historical Final F1 — `historical_final_test.parquet`
- Recent Final F1 — `recent_final_test.parquet`
- Mixed Final F1 — `mixed_final_test.parquet` (combined confusion matrix)

> **DECIDED (O3):** Mixed F1 is **reporting only** — not a promotion gate. DDAP remains the sole promotion methodology.

> **OPEN (O2):** Which historical dataset for DDAP in production lab — `validation.csv` vs `historical_final_test.parquet`? **Not closed** by replay freeze.

### 20.2 UI separation (promotion vs reporting)

**Adaptive cycle — DDAP panel (promotion):**

```text
DDAP EVALUATION
Historical:  deployed …  candidate …
Recent:      deployed …  candidate …
Historical stability     PASS / FAIL
Recent improvement       PASS / FAIL
Decision                 ACCEPT / REJECT
```

**Registered model — N14 panel (reporting):**

```text
Historical Final F1
Recent Final F1
Mixed Final F1        ← reporting only
```

> **DO NOT:** Merge into a misleading three-metric promotion display.

---

## 21. Production ACTIVE vs Session ACTIVE

> **DECIDED:** Two independent concepts.

| Concept | Storage | Used by |
|---------|---------|---------|
| **Production ACTIVE** | `production/artifacts/url/current.json` | URL scanner, normal API, real detections |
| **Session ACTIVE** | `demo_sessions.session_active_model_id` + session artifact dir | Adaptive Lab only |

```mermaid
flowchart LR
    subgraph Prod["Production"]
        PA[current.json → v1.9]
        SCAN[URL Scanner]
        SCAN --> PA
    end

    subgraph Demo["Demo Session #17"]
        START[Starting: baseline-nb08]
        SA[Session ACTIVE: demo-v2]
        START --> SA
    end

    PA -.->|unchanged by demo| SCAN
```

> **DO NOT:** Demo adaptation changing Production ACTIVE.  
> **DO NOT:** Demo candidates written to `production/artifacts/url/` (FYP default).

---

## 22. Adaptive Lab (Model-Agnostic)

### 22.1 Starting model selection

> **DECIDED:** Adaptive Lab may start from **any registered model** where:
- `adaptive_compatible: true`
- Manifest validates FE v2 XGBoost contract
- Artifact load succeeds

Examples: `baseline-nb08`, `v1.5`, `v1.9` — availability depends on registered artifacts.

> **DO NOT:** Assume every historical version has a loadable joblib on every machine (binaries gitignored).

### 22.2 Lineage-aware batch selection

> **DECIDED:** Selected starting model → read `training_lineage.consumed_batch_ids` → only batches **not** in lineage are eligible.

> **CURRENT limitation (O10):** Imported research models (v1.0–v1.9) have:
- ✅ `previous_version` chain
- ✅ `training_size` / `base_training_sample_count` deltas
- ✅ `ddap_eval_id` in promotion_reason
- ❌ **No batch IDs or sample IDs**

> **PROPOSED:** For imported models, batch eligibility uses **conservative rules**:
- Demo batches with index **greater than** inferred promotion sequence may be eligible
- OR require lab to start from `baseline-nb08` for full batch sequence integrity
- Document **PARTIAL LINEAGE** in UI when starting from v1.5+ without production-recorded batch history

> **OPEN (O9):** Exact compatibility algorithm for demo batches vs inferred research lineage.

### 22.3 Demo session flow

```mermaid
flowchart TD
    M[Select compatible starting model] --> L[Lineage check]
    L --> B[Filter eligible demo batches]
    B --> S[Create demo session]
    S --> SA[Session ACTIVE = starting model]
    SA --> C[Run adaptive cycle]
    C --> D{DDAP pass?}
    D -->|Yes| SP[Session promotion → demo-vN]
    D -->|No| SA
    SP --> SA2[Session ACTIVE updated]
```

> **DECIDED:** Sequential cycles within a session update **Session ACTIVE only**.

### 22.4 Methodological basis

> **DECIDED:** Adaptive Lab uses the **same frozen URL methodology as production** (§3A): 500 monitoring window, RWR W=10,000, replay M=5,000 SCR, O_full, fresh XGBoost, DDAP promotion, N14 reporting. **Not** Experiment H reduced baseline. **Not** PPAW. **Not** full cumulative adaptive retraining.

Demo difference is **data source / environment only** — replay draws from the demo session's eligible adaptive history, never from production or unrelated research stores by default.

---

## 23. Normal Production Adaptive Flow

> **DECIDED:** Real adaptation is a first-class production path — not lab-only.

```mermaid
flowchart TD
    A[User URL scan] --> B[Production ACTIVE model]
    B --> C[Detection stored]
    C --> D[User feedback]
    D --> E[PENDING]
    E --> F[Verification]
    F --> G[VERIFIED]
    G --> H[Production adaptive pool]
    H --> I{≥ 500 verified?}
    I -->|No| ACC[Status: ACCUMULATING]
    I -->|Yes| RDY[Status: READY]
    RDY --> J[Run Production Adaptive Cycle]
    J --> K{Drift?}
    K -->|No| REC[Record cycle — no retrain]
    K -->|Yes| ELIG[Determine eligible adaptive history]
    ELIG --> RT[R_t ≤ 10,000]
    ELIG --> MT[M_t ≤ 5,000 SCR]
    RT --> TR[Train candidate: O_full + R_t + M_t]
    MT --> TR
    OF[O_full] --> TR
    TR --> DDAP[DDAP evaluation]
    DDAP --> OP[Operational promotion decision]
    OP --> PA[May update Production ACTIVE]
```

### 23.1 Production adaptive status UI

> **PROPOSED:** Production Status page shows real counts:

```
Production ACTIVE: v1.9
Verified samples: 327 / 500
Window status: ACCUMULATING
Last cycle / drift / retrain / promotion: …
```

> **PROPOSED:** When READY, enable **Run Production Adaptive Cycle** (explicit action).

---

## 24. Adaptive Cycle Visualization

> **PROPOSED:** Poll-based progress (`adaptive_cycle_events`) — no WebSockets initially.

Works for **both** demo and production cycles. Fields: stage, sample_index, current URL, running TP/TN/FP/FN totals.

> **DO NOT:** Artificially slow inference for animation.

### 24.1 Training composition panel (every retraining event)

> **PROPOSED:** Adaptive Lab and production cycle detail must show **actual cycle counts** — not hardcoded frontend values.

```text
TRAINING COMPOSITION
──────────────────────────────────────
Historical baseline O_full      850,868  (fixed baseline size)

Recent adaptive R_t              <actual ≤ 10,000>
Replay memory M_t                <actual ≤ 5,000>
Holdout excluded                   <actual>
Total effective training rows    <actual>
Adaptive representation          <actual %>

RWR                         YES
RWR window                  10,000
Replay                      YES
Replay size                 5,000
Replay method               SCR (seed 42)
PPAW                        NO
Fresh retrain               YES
Model                       XGBoost
DDAP                        YES (δ=0.004945, H=500)
──────────────────────────────────────
```

Early cycles example: `R_t = 7,500`, `M_t = 0` — "Replay not yet required."  
Later: `Adaptive history stored: 12,000` → `R_t = 10,000`, older pool `2,000` → `M_t = 2,000`.  
Saturated: `Adaptive history stored: 40,000` → `R_t = 10,000`, older pool `30,000` → `M_t = 5,000` (SCR cap).

Eligibility/holdout exclusions may reduce counts below these illustrative totals — UI must display **actual eligible counts** from the cycle record.

### 24.2 DDAP vs N14 panels

See §20.2 — promotion and reporting panels remain visually separate.

## 25. Sample Explorer

> **DECIDED:** Same explorer component for demo and production cycles. Every row tagged with `source: DEMO | PRODUCTION`.

| Field | Notes |
|-------|-------|
| URL, verified label | Demo: ground truth; Production: verified label only |
| Prediction, probability | From cycle starting model |
| TP/TN/FP/FN | Derived |
| `cycle_id`, `batch_id`, `model_id` | Required |
| `training_role` (cycle-scoped) | **PROPOSED:** `RECENT_WINDOW` \| `REPLAY` \| `NOT_SELECTED` \| `HOLDOUT` — relationship for this cycle, not a permanent sample property |

Example explorer rows:

```text
Sample X  Source: DEMO       Adaptive role: REPLAY          Cycle: 14
Sample Y  Source: PRODUCTION Adaptive role: RECENT_WINDOW   Cycle: 22
```

> **PROPOSED data model:** Store training role as **`adaptive_cycle_sample_membership`** (cycle_id + sample_id + role) rather than mutating the sample record — the same sample may have different roles across cycles.

> **DO NOT:** Show unverified user labels as ground truth.

> **CURRENT:** NB09 `online_predictions_full.csv` provides research import template. Production cycles require new Parquet export (**PROPOSED**).

---

## 26. Model Comparison

> **DECIDED:** Separate page/feature — not in URL scanner.

- Load two+ **registered compatible** models
- Same URL → side-by-side predictions
- Aggregate metrics only from **same evaluation datasets**
- **DO NOT** claim improvement without ground truth

> **PROPOSED API:** `GET /api/v1/models/url` (list registered), `POST /api/v1/models/url/compare` (same URL, multiple model IDs).

---

## 27. Demo Session Reset

> **DECIDED:** Reset operates **only** on demo-session state.

**Must never:**
- Change `production/artifacts/url/current.json`
- Delete production model history
- Modify research `models/`, `reports/`, `datasets/`, `data/final_evaluation/`
- Delete real production feedback or production cycles

**Reset does:**
- Close/archive demo session
- Clear session ACTIVE and session candidate artifacts
- Remove demo-session DB rows
- Clear demo-session cycle outputs under `demo/sessions/{id}/`

> **Correction from v1.0 doc:** Reset Demo **must not** restore or modify `current.json`.

---

## 28. Model & Dataset Lineage

```mermaid
flowchart TD
    DV[dataset_versions] --> TR[training_runs]
    AB[adaptive_batches] --> TR
    TR --> CM[candidate_model]
    CM --> DDAP[DDAP evaluation]
    DDAP --> OP[operational promotion]
    OP --> MV[model_versions registry]
```

> **PROPOSED:** Production-recorded lineage (complete):
- `consumed_batch_ids`, `training_run_id`, `parent_model_id`, baseline hash, FE contract
- **R_t / M_t identity:** replay seed, SCR strategy version, eligible counts, membership parquet paths
- **DDAP evaluation ID**, holdout exclusion set reference
- **Starting ACTIVE model** at cycle start

### 28.1 Training run record (candidate lineage)

Each candidate training run should eventually preserve:

```text
Parent model
Historical dataset version (O_full hash / row count)
Recent adaptive window identity (R_t membership export)
Replay memory identity (M_t membership export)
Replay strategy / version
Replay seed
DDAP evaluation ID
Training size (O + R_t + M_t effective rows)
Feature contract
PPAW off / RWR on / replay on flags
```

> **CURRENT:** Research metadata v1.0–v1.9 has version chain + `training_size` but **no batch IDs** and no R_t/M_t membership — production-generated models must improve on this.

### 28.2 Cycle composition persistence (reproducibility)

Replay selection requires reproducible cycle composition. For each retraining event, reconstruct:

```text
Which O version?
Which R_t rows?
Which M_t rows?
Which holdout rows excluded?
Which model was starting ACTIVE?
Which candidate was created?
```

> **PROPOSED:** Metadata relationships + Parquet membership exports — **not** full feature vectors in PostgreSQL.

Conceptual layout per cycle:

```text
cycles/cycle_014/
├── recent_membership.parquet
├── replay_membership.parquet
├── holdout_membership.parquet
├── predictions.parquet
└── metadata.json
```

PostgreSQL `adaptive_cycles` stores paths + summary counts; Parquet holds row-level membership.

> **CURRENT:** Research-imported models — **partial lineage only** (version chain, training_size). **Cannot prove** which demo batches v1.5–v1.9 already saw.

> **DECIDED:** UI must display lineage confidence: `FULL` (production-trained) vs `PARTIAL` (research import).

---

## 29. PostgreSQL Responsibilities

> **DECIDED:** Single normalized schema with `source` discriminator — not duplicate schemas.

| Table | Key fields |
|-------|------------|
| `model_versions` | `model_id`, role, state, manifest JSON, artifact path |
| `detections` | model_id FK, source=`user_scan` |
| `feedback` | detection_id, user_label, status |
| `feedback_verifications` | audit trail |
| `adaptive_batches` | `source` RESEARCH/DEMO/PRODUCTION, parquet path, lineage |
| `adaptive_cycles` | `source`, session_id nullable, starting_model_id, O/R_t/M_t counts, composition paths, outcomes |
| `adaptive_cycle_sample_membership` | cycle_id, sample_id, training_role (RECENT_WINDOW/REPLAY/HOLDOUT/NOT_SELECTED) |
| `adaptive_cycle_events` | progress polling |
| `training_runs` | lineage, consumed batches |
| `model_evaluations` | DDAP vs N14 metric columns separated |
| `demo_sessions` | starting_model_id, session_active_model_id, status |

> **PROPOSED:** `adaptive_cycles.source = PRODUCTION | DEMO` — research history stays filesystem import, not masquerading as production rows.

Sample-level features: **Parquet**; PostgreSQL stores paths + indexes.

---

## 30. Backend Architecture

```
production/backend/app/
├── api/v1/
│   ├── detect.py
│   ├── detections.py
│   ├── feedback.py
│   ├── models.py
│   ├── adaptive.py              # Production adaptive status/cycles
│   └── adaptive_lab.py          # Demo sessions
├── services/
│   ├── url_inference_service.py
│   ├── model_registry_service.py
│   ├── model_comparison_service.py
│   ├── evaluation_service.py    # N14 reporting
│   ├── adaptive_engine/         # Shared core
│   │   ├── core.py
│   │   ├── production_runner.py
│   │   └── demo_runner.py
│   └── research_artifact_reader.py
├── adapters/
│   ├── feature_engineering.py
│   └── ml_adaptive.py
└── db/
```

---

## 31. Proposed API Surface

### Inference & models (early phases)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/v1/health` | Health |
| POST | `/api/v1/detect/url` | Production ACTIVE only |
| GET | `/api/v1/models/url/current` | Production ACTIVE metadata |
| GET | `/api/v1/models/url` | List registered models |
| GET | `/api/v1/models/url/{id}` | Manifest |
| POST | `/api/v1/models/url/compare` | Same-URL multi-model (optional Phase 2) |

### Production adaptive (later)

| GET | `/api/v1/adaptive/status` | Window readiness, ACTIVE, counts |
| GET | `/api/v1/adaptive/cycles` | Production cycles |
| POST | `/api/v1/adaptive/cycles` | Run production cycle (explicit) |
| GET | `/api/v1/adaptive/cycles/{id}/samples` | Paginated |

### Adaptive Lab

| GET | `/api/v1/adaptive-lab/models` | Compatible starting models |
| GET | `/api/v1/adaptive-lab/models/{id}/compatible-batches` | Lineage-filtered |
| POST | `/api/v1/adaptive-lab/sessions` | Create session |
| POST | `/api/v1/adaptive-lab/sessions/{id}/cycles` | One cycle |
| GET | `/api/v1/adaptive-lab/sessions/{id}` | Session state |
| POST | `/api/v1/adaptive-lab/sessions/{id}/reset` | Reset demo |

| GET | `/api/v1/adaptive/history/research` | Read-only import |

> **Wait:** `POST /detect/email`, WebSockets.

---

## 32. Frontend Architecture

### Navigation

> **DECIDED:**

```
USER
├── Dashboard
├── URL Scanner              ← Production ACTIVE only
├── Email Scanner            ← stub
└── Detection History

RESEARCH / SYSTEM
├── Model Performance        ← registry + N14 metrics
├── Model Comparison         ← optional Phase 2+
└── Adaptive Learning
    ├── Production Status    ← real verified pool + readiness
    ├── Adaptive History     ← filter: PRODUCTION | DEMO | RESEARCH
    ├── Adaptive Lab         ← demo sessions
    └── Cycle Detail / Sample Explorer
```

> **DECIDED:** Production Status ≠ Adaptive Lab. History filters by source; research data read-only import.

---

## 33. Email Integration Boundary

> **DECIDED:** Stub until email inference exists. Shared tables with `modality` column. No fake predictions.

---

## 34. Testing Strategy

| Layer | Focus |
|-------|-------|
| Manifest compatibility | Reject FE v1, wrong feature order |
| Registry | Multiple models; ACTIVE pointer; load non-ACTIVE |
| UrlInferenceService | Always uses ACTIVE |
| Demo isolation | Session promotion does not change `current.json` |
| Lineage | Batch excluded when in `consumed_batch_ids` |
| Shared engine | DDAP path invoked; RWR+replay corpus; PPAW off; not validation-F1-only |

---

## 35. Data Leakage Protections

See §19 plus:

> **DECIDED rules:**
1. Demo batches audited against train/val/test/final_eval overlap before packaging
2. DDAP holdout rows excluded from training (`DDAPRegistry` pattern)
3. Eval parquets never enter training exports
4. Research artifacts read-only in production UI
5. Starting model lineage controls batch eligibility
6. **Replay memory must never contain:** frozen evaluation data, DDAP holdout samples, temporally ineligible samples, samples outside current environment/session, unverified production feedback
7. **R_t ∩ M_t = ∅** — enforced at selection time (research SCR implementation)
8. Replay scope defaults to **current adaptive environment/session**

---

## 36. Security / Feedback Poisoning

> **DO NOT:** Auto-verify feedback. Rate-limit scans. Dedupe feedback per detection.

---

## 37. Critical Safety / Scientific Rules

> **DO NOT:**

1. Demo adaptation changing Production ACTIVE  
2. Research experiments auto-changing Production ACTIVE  
3. Raw user feedback entering training  
4. Unverified labels as ground truth  
5. Adapting on batches already in model lineage (when lineage known)  
6. Frozen evaluation data in training  
7. Mixing demo and production adaptive data  
8. Presenting research data as production data  
9. Presenting Mixed F1 as promotion criterion  
10. Presenting 500-sample readiness as guaranteed retrain  
11. Confusing DDAP pass with operational deployment (if manual promotion retained)  
12. Loading incompatible FE/model artifacts together  
13. Treating 500-sample monitoring window as the retraining corpus  
14. Using PPAW or full cumulative adaptive union when frozen methodology requires RWR + replay  
15. Pulling replay samples from another environment/session  
16. Presenting ModelComparator validation-F1 promotion as equivalent to DDAP  

---

## 38. Configuration

> **PROPOSED:**

```yaml
research_root: ../..
production_artifacts_dir: ./artifacts/url
production_active_pointer: ./artifacts/url/current.json
baseline_train_path: ../../datasets/ml/train.csv    # read-only
demo_session_storage: ./storage/adaptive/url/demo
production_adaptive_storage: ./storage/adaptive/url/production
eval_parquets: ../../data/final_evaluation/
```

---

## 39. Development Phases

### Phase 0 — Architecture freeze ✅

- Document v2.1.0 approved (URL adaptive methodology frozen)
- **O1, O7 decided**
- **O3 decided** (Mixed F1 reporting-only)

### Phase 1 — Production model registry + URL inference

- Root `pyproject.toml` editable install
- Register `baseline-nb08` (REFERENCE) + `v1.9` (ACTIVE) + available v1.x metadata
- Manifest schema with role/state/compatibility
- Model loader with rejection rules
- `UrlInferenceService` (ACTIVE only)
- Compatibility tests
- **No FastAPI, no adaptive runners**

### Phase 2 — FastAPI foundation

- Health, detect/url, models/current, models list
- Optional compare endpoint

### Phase 3 — Persistence

- PostgreSQL: detections, model_versions, lineage foundations

### Phase 4 — Core frontend

- Scanner, result, history, model info

### Phase 5 — Feedback + verification

- PENDING → VERIFIED/REJECTED
- Production adaptive pool accumulation
- 500-sample readiness status

### Phase 6 — Adaptive observability

- Production status UI
- Cycle history + sample parquet persistence
- N14 reporting + research history import
- Sample explorer (production cycles)

### Phase 7 — Shared adaptive engine

- Resolve **O2**, promotion wiring (**DDAP not ModelComparator** — mandatory)
- `adaptive_engine/core.py` + production_runner + demo_runner
- **500 monitoring window** (drift / readiness)
- **RWR W=10,000** → R_t construction
- **Replay M=5,000 SCR** (seed 42) → M_t construction
- **O_full** baseline (850,868)
- **PPAW off**
- **Fresh XGBoost** retraining
- **DDAP promotion** (δ=0.004945, H=500)
- **Cycle composition persistence** (membership parquets + metadata)
- Cycle result schema with training composition counts

### Phase 8 — Adaptive Lab

- Model-agnostic sessions (**O9** batch rules)
- Lineage-aware batch picker
- Demo visualization: training composition panel, replay development over time, DDAP vs N14 split
- Reset + Session ACTIVE promotion
- Same RWR + replay + DDAP methodology as production

### Phase 9 — Real production adaptive execution

- Production runner on verified pool (same methodology as demo)
- Candidate artifacts + DDAP
- **O8** operational promotion policy
- Production ACTIVE update

### Phase 10 — Email integration

- After email contract ready

---

## 40. Decisions Already Frozen

| ID | Decision |
|----|----------|
| — | `production/` boundary; no research reorganization |
| O1 | Initial Production ACTIVE = **v1.9** |
| — | `baseline-nb08` registered as **BASELINE / REFERENCE** |
| — | Multi-model registry; loadable ≠ ACTIVE |
| — | Normal scanner uses `current.json` only |
| O7 | Editable package install; no PYTHONPATH hacks |
| — | Adaptive Lab model-agnostic (compatible registered models) |
| — | Production ACTIVE ≠ Session ACTIVE |
| — | One shared adaptive methodology/core |
| — | Real verified feedback → production adaptation path |
| — | **500 verified = monitoring / cycle window READY**, not retraining corpus |
| — | Adaptive cycle ≠ guaranteed retraining |
| — | Cumulative adaptive history retained even when not all rows enter training |
| — | RESEARCH / DEMO / PRODUCTION data separation |
| — | **Final URL adaptive training: T_t = O_full ∪ R_t ∪ M_t** (§3A) |
| — | **O_full = 850,868** — full historical baseline; reduced baseline (Exp H) not production default |
| — | **RWR enabled; W = 10,000** |
| — | **Replay enabled; M = 5,000; SCR; seed 42** |
| — | **PPAW disabled** (Exp C rejected) |
| — | **Fresh XGBoost** candidate; threshold **0.5**; FE v2 |
| — | **DDAP promotion** (δ=0.004945, H=500); not ModelComparator |
| O3 | **Mixed F1 is NOT a promotion gate** — N14 reporting only |
| — | Production and demo runners use same RWR + replay + DDAP methodology |
| — | Replay scope = current adaptive environment/session (default) |
| — | Demo candidates stay out of production registry (FYP) |
| — | Reset Demo never touches `current.json` or research artifacts |
| — | User labels ≠ ground truth |

---

## 41. Open Decisions

| ID | Question | Blocks |
|----|----------|--------|
| **O2** | DDAP historical world: `validation.csv` vs `historical_final_test.parquet`? | Phase 7 promotion validity — **unchanged by replay freeze** |
| **O4** | Exact demo batch source slices + packaging | Phase 8 |
| **O8** | Auto vs explicit operational promotion after DDAP pass (production)? | Phase 9 |
| **O9** | Exact batch-lineage compatibility algorithm; partial lineage UX | Phase 8 — **more critical with replay eligibility** |
| **O10** | How much historical lineage is reconstructable? | **CURRENT:** partial only — batch IDs absent; **R_t/M_t membership absent in research imports** |
| **O11** | Store `features_json` in PostgreSQL vs Parquet-only for detections? | Phase 3 schema |
| **O12** | Which v1.0–v1.8 versions to register if joblib missing on clone? | Phase 1 bootstrap |

> **Closed in v2.1.0:** **O3** — Mixed F1 promotion gate → **DECIDED NO** (see §40).

---

## 42. Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| Default `evaluate_adaptive_cycle` uses ModelComparator not DDAP | **Critical** | Production engine **must** use DDAP; never inherit comparator-only promotion (§3A frozen) |
| Default retraining uses full adaptive ∪ O with PPAW on | **Critical** | Override to O ∪ R_t ∪ M_t, PPAW off, RWR+replay on |
| `VersionManager.promote_candidate` mutates `deployed_dir` | **High** | Isolated session dirs for demo |
| Research metadata lacks batch / R_t / M_t lineage | **High** | PARTIAL lineage UX; membership parquets for production cycles |
| Two "Historical F1" definitions (DDAP vs N14) | **High** | Label UI sections separately (§20.2) |
| Replay cross-environment leakage | **High** | Session/environment scoped replay pools (§14.4) |
| `adaptive_sample_count: 0` despite training_size growth | **Medium** | Do not trust field for lineage; use production-recorded counts |
| Gitignored joblib binaries | **Medium** | Bootstrap script + document artifact prerequisites |
| Imported metrics not comparable across experiments | **Medium** | Provenance tags on every chart |

---

## 43. Definition of Done

Production MVP complete when:

1. URL scanner uses Production ACTIVE (`v1.9`) via registry  
2. Multiple models registered; comparison and lab can load non-ACTIVE models  
3. Detections + feedback + verification persisted  
4. Production adaptive status shows real verified count / 500 readiness  
5. Shared adaptive engine runs production and demo cycles with **O ∪ R_t ∪ M_t + DDAP** (not comparator-only)  
6. Demo sessions isolated — no production ACTIVE change  
7. Sample explorer works for demo and production cycles; training roles visible when retraining occurred  
8. Adaptive History shows RESEARCH / DEMO / PRODUCTION separately  
9. DDAP vs N14 metrics visually separated; training composition panel shows actual counts  
10. Reset Demo safe per §27  

---

## 44. Change Log

| Version | Date | Changes |
|---------|------|---------|
| 1.0.0 | 2026-07-27 | Initial architecture document |
| 2.0.0 | 2026-07-27 | Multi-model registry; role/state; model-agnostic lab; Production vs Session ACTIVE; shared adaptive engine; real production adaptation; lineage rules; DDAP vs N14 UI split; revised phases; O1/O7 decided |
| 2.1.0 | 2026-07-27 | **Frozen URL adaptive methodology** (§3A): O_full + RWR (10k) + Replay SCR (5k) + DDAP; PPAW rejected; reduced baseline research-only; 500 monitoring vs 10k/5k training distinction; Exp G evidence; replay lifecycle + lineage; training composition UI; cycle membership persistence; O3 decided; Phase 7–9 scope updated |

---

## Appendix A — Critical Review (Repository Evidence)

1. **Shared adaptive core feasible?** **Yes** — compose `AdaptiveLearningPipeline`, `RetrainingEngine`, `ddap.py` with injected paths and DDAP promotion override.

2. **Research-specific paths?** `VersionManager(DEPLOYED_MODEL_DIR)`, `nb09_experiment` report paths, `TRAIN_CSV_PATH` — all injectable via adapters.

3. **Global mutation danger?** **Yes** — `promote_candidate` writes to `deployed_dir`. Demo runner **must** use session-local directory.

4. **Historical model as lab start?** **Yes** if FE v2 XGBoost joblib loads and manifest validates.

5. **Lineage metadata exists?** **Partial** — `previous_version`, `training_size`, `ddap_eval_id`; **not** batch/sample IDs (`adaptive_sample_count` unreliable).

6. **Identify batches per historical model?** **No** — cannot from current metadata alone.

7. **500-sample window for sequential cycles?** **Yes** — sliding window deque replaces oldest; works for repeated production cycles.

8. **DDAP reusable without modification?** **Yes** — `evaluate_dual_distribution`, `ddap_promotion_decision` are pure functions.

9. **New instrumentation needed?** Pre-cycle batch scoring, per-sample cycle parquet, progress events, batch lineage in DB, DDAP wiring outside default comparator.

10. **Conflicts with methodology?** Default pipeline uses **ModelComparator + full adaptive ∪ O + PPAW default** — **conflicts** with frozen §3A stack. Production must implement **O ∪ R_t ∪ M_t, PPAW off, DDAP promotion**.

11. **Replay reproducible?** **Yes** in research — SCR with seed 42 in `replay_memory.py`; production must persist membership exports per cycle.

---

## Appendix B — Key Repository Files

| Path | Relevance |
|------|-----------|
| `src/ml/adaptive/adaptive_pipeline.py` | Cycle orchestration; window gate; comparator promotion |
| `src/ml/adaptive/ddap.py` | DDAP evaluation + promotion decision |
| `src/ml/adaptive/version_manager.py` | Filesystem promotion — isolate for demo |
| `src/ml/adaptive/replay_memory.py` | SCR replay selection; R_t/M_t construction (Exp G) |
| `src/ml/adaptive/rwr.py` | Recent window R_t selection |
| `src/ml/adaptive/config.py` | Window size, DDAP δ/H, RWR/PPAW flags (research defaults ≠ frozen production) |
| `reports/experiment_g/full/experiment_summary.json` | G vs F evidence; frozen G protocol |
| `reports/experiment_f/experiment_summary.json` | F DDAP + RWR protocol |
| `reports/experiment_c/hard_validation_10k/` | PPAW rejection evidence |
| `reports/experiment_h/endpoint_comparison.csv` | G vs H-Adaptive N14-compatible endpoints |
| `models/deployed/metadata.json` | v1.9 bootstrap source |
| `models/archive/metadata_v*.json` | Version chain v1.0–v1.8 |
| `models/tuned/XGBoost/model_bundle.json` | baseline-nb08 metadata |
| `src/ml/final_model_evaluation.py` | N14 three-metric reporting |
| `docs/Final_Mixed_Distribution_Evaluation_Design.md` | Metric definitions |
