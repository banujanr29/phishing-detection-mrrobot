# Incremental XGBoost Adaptation — Investigation Report

**Status:** Investigation only — **no code modified, no training executed, no experiments run**  
**Date:** 2026-07-25  
**Scope:** Can the existing URL phishing-detection pipeline support snapshot-based incremental XGBoost adaptation?  
**Related documents (unchanged):** Experiments A–F artefacts, `docs/Experiment_G_Replay_Memory_Design.md`

---

## 1. Executive summary

This report inspects the repository and XGBoost 3.3.0 behaviour to determine whether **updating a deployed XGBoost snapshot** (`M_{t+1} = Update(M_t, B_t)`) is technically valid and scientifically preferable to the current **scratch retraining** paradigm (`M_{t+1} = Train(O \cup R_t)`).

**Findings:**

| Question | Answer |
|----------|--------|
| Are current candidates trained from scratch? | **Yes** — every candidate clones a fresh `XGBClassifier` and fits on `O ∪ R_t` (~860k rows). |
| Can XGBoost continue from a saved booster? | **Yes, technically** — `XGBClassifier.fit(..., xgb_model=booster)` adds new trees; `process_type="update"` refreshes/prunes existing trees (different semantics). |
| Does continuation guarantee historical retention? | **No** — old trees remain but new trees/residual fitting shift the **additive margin**; thresholded predictions can change on historical data. |
| Is this true online learning? | **No** — batch continued boosting / rehearsal; not Hoeffding-tree-style streaming learning. |
| Is indefinite continuation sustainable? | **No without bounds** — tree count grows as \(N + tK\); Experiment F-scale cadence (~98 updates) requires a **tree budget or rebase policy**. |
| Does snapshot adaptation replace Experiment G? | **No** — G tests replay in **scratch retraining**; snapshot tests a **different architecture** (incremental ensemble growth). |
| **Final decision** | **5 — RUN G FIRST, SNAPSHOT AS FUTURE WORK** (see §16) |

A **minimal snapshot feasibility test** (§13) is optional and low-cost but **does not block** G-dev. It should not replace G.

---

## 2. Current XGBoost implementation

### 2.1 Package and API

| Item | Value | Source |
|------|-------|--------|
| XGBoost version | **3.3.0** | `models/tuned/XGBoost/model_bundle.json`; runtime `import xgboost` |
| API in use | **`XGBClassifier`** (sklearn wrapper) | `src/ml/baselines.py:create_xgboost` |
| Not used for adaptive training | `xgb.train()` low-level API | — |
| Persistence | **`joblib.dump` / `joblib.load`** | `src/ml/adaptive/version_manager.py:244`, `:297` |
| Authoritative deployed artefact | `models/deployed/current_model.joblib` | `version_manager.py` docstring |

Factory and defaults:

```166:208:src/ml/baselines.py
def create_xgboost(
    *,
    random_state: int = RANDOM_STATE,
    eval_metric: str = "logloss",
    n_estimators: int = 100,
    ...
) -> BaseEstimator:
    ...
    return XGBClassifier(**params)
```

Champion hyperparameters (NB07, frozen for adaptive retraining):

```57:66:src/ml/adaptive/retraining_engine.py
_DEFAULT_XGBOOST_PARAMS: dict[str, Any] = {
    "subsample": 1.0,
    "reg_lambda": 1.0,
    "n_estimators": 300,
    "min_child_weight": 5,
    "max_depth": 6,
    "learning_rate": 0.2,
    "colsample_bytree": 0.7,
}
```

### 2.2 Champion v1.0 verified properties (read-only inspection)

Inspected `models/archive/model_v1.0.joblib` without modification:

| Property | Value |
|----------|-------|
| Type | `xgboost.sklearn.XGBClassifier` |
| `n_estimators` | 300 |
| `num_boosted_rounds()` | 300 |
| `objective` | `binary:logistic` |
| `learning_rate` | 0.2 |
| `max_depth` | 6 |
| `eval_metric` | `logloss` |
| `random_state` | 42 |
| On-disk size | ~0.65 MB |

Original training corpus: **850,868 rows** (`metadata_v1.0.json`, `model_bundle.json`).

### 2.3 Training wrapper and cloning

All supervised training routes through `train_model`, which **always clones** before fit:

```228:261:src/ml/train_eval.py
def train_model(
    model: BaseEstimator,
    X_train: ...,
    y_train: ...,
    ...
) -> tuple[BaseEstimator, float]:
    estimator = clone(model)
    ...
    estimator.fit(X_train, y)
```

Adaptive candidate training:

```326:343:src/ml/adaptive/retraining_engine.py
    def _default_xgboost_trainer(...):
        """Train a fresh XGBoost classifier with the official champion hyperparameters."""
        estimator = create_xgboost(
            random_state=RANDOM_STATE,
            **self._xgboost_params,
        )
        fitted, _ = train_model(
            estimator,
            X_train,
            y_train,
            sample_weight=sample_weight,
        )
        return fitted
```

**Conclusion:** Adaptive candidates are **always trained from scratch** on a new estimator instance. No `xgb_model` continuation path exists in the pipeline today.

### 2.4 Model loading and promotion

- Load deployed: `VersionManager.get_current_model()` → `joblib.load(current_model.joblib)` (`version_manager.py:281–297`)
- Promote: stage new candidate via `joblib.dump`, atomic replace (`version_manager.py:244–263`)
- Previous version archived to `models/archive/model_v{version}.joblib`
- **No warm-start or booster continuation** in promotion path

### 2.5 Barriers to continued training (implementation, not XGBoost)

Nothing in XGBoost 3.3.0 prevents continuation. The **pipeline** prevents it because:

1. `train_model` uses `sklearn.base.clone()` — discards fitted booster state
2. `_default_xgboost_trainer` always instantiates a **new** `XGBClassifier(n_estimators=300)`
3. No call site passes `xgb_model=` to `fit()`
4. Retraining corpus is always **`original_train ∪ adaptive_window`**, not “deployed snapshot + delta batch”

Adding snapshot adaptation would require a **new training path** (not a parameter tweak), while keeping FE v2, features, and prediction interface unchanged.

---

## 3. Current retraining behaviour (Experiments D–F)

### 3.1 Corpus formula

\[
T_t = O \cup R_t, \quad |R_t| = \min(W, |A_{elig}(t)|), \quad W = 10{,}000
\]

Implemented in `DDAPRegistry.build_rwr_training_frame` → `select_recent_adaptive_window` (`ddap.py:253–264`, `rwr.py:60–74`).

`rwr.py` documents:

> *Storage retains the full cumulative adaptive history. Candidate training uses only the most recent W verified samples.*

### 3.2 Experiment F scale (reference)

| Metric | Value |
|--------|------:|
| \|O\| | 850,868 |
| Typical \|R_t\| at saturation | 10,000 |
| Combined training rows | ~860,868 |
| Retrain attempts | 98 |
| DDAP evaluations | 97 |
| Training time per candidate | ~8–11 s (logs) |

Each retrain refits **300 trees** on ~860k rows from scratch.

---

## 4. XGBoost continuation mechanisms (XGBoost 3.3.0)

Three distinct mechanisms must **not** be conflated.

### 4.A Continued boosting (add new trees)

**Mechanism:** Start from existing booster; fit **K additional** boosting rounds on new data. Old trees remain; new trees fit **residuals** of the combined ensemble.

**API (sklearn):**

```python
booster = deployed.get_booster()
candidate = XGBClassifier(
    n_estimators=K,           # additional rounds only
    learning_rate=0.2,        # should match champion unless pre-registered
    max_depth=6,
    # ... other frozen hyperparams
)
candidate.fit(X_new, y_new, xgb_model=booster)
# candidate.get_booster().num_boosted_rounds() == 300 + K
```

Official demo: [XGBoost continuation example](https://xgboost.readthedocs.io/en/latest/python/examples/continuation.html) (verified for 3.3.x).

**What changes:** Tree **count** increases. Split structure of old trees unchanged. New trees adapt to labelling signal in \(B_t\) not explained by \(F_t(x)\).

**What this is:** Batch **continued gradient boosting**, not online learning.

### 4.B Refresh / update existing trees (`process_type="update"`)

**Mechanism:** Does **not** add standard new trees. Iterates over existing trees applying updaters such as:

| Updater | Effect |
|---------|--------|
| `refresh` | Recompute node statistics and (optionally) **leaf values** on new data; **split conditions unchanged** |
| `prune` | Remove splits/nodes subject to `gamma`, `max_depth` |

Requires low-level `xgb.train` with e.g.:

```python
xgb.train(
    {"process_type": "update", "updater": "refresh", "refresh_leaf": True},
    dtrain,
    num_boost_round=n_rounds,
    xgb_model=existing_booster,
)
```

XGBoost documentation states: *"Modifying existing trees is not a well established use for XGBoost, so feel free to experiment."* ([update_process demo](https://xgboost.readthedocs.io/en/stable/python/examples/update_process.html))

**What changes:** Leaf weights / cover statistics; optionally same predictions if `refresh_leaf=False`.

**What this is NOT:** Equivalent to continued boosting. Tree count may stay the same or shrink (prune); no standard residual tree addition.

**Sklearn gap:** `XGBClassifier.fit(xgb_model=...)` with default `process_type` adds trees; refresh/prune typically needs **`xgb.train`** or explicit `process_type` in params — **not wired in this project**.

### 4.C True online learning — comparison only

XGBoost (batch or continued boosting) is **not** a true online learner:

| Property | XGBoost continued boosting | Hoeffding / ARF / SGD online |
|----------|---------------------------|------------------------------|
| Data assumption | Batch matrix per update | Stream, one/pass or mini-batch |
| Model structure | Fixed tree ensemble grows | Incremental tree splits / weights |
| Theoretical guarantees | None for drift under continuation | PAC-style bounds (Hoeffding) |
| Single-pass over stream | No — retrains on batch \(B_t\) | Yes |
| `partial_fit` | No | Yes (SGD, naive Bayes streams) |

**Dissertation terminology:** Call snapshot continuation **"continued batch boosting"** or **"incremental ensemble extension"** — **not** "online learning" or "continual learning" without qualification.

---

## 5. Does the snapshot actually “remember”? (Mathematical analysis)

### 5.1 What is encoded in the ensemble

For binary logistic objective, the model score is an **additive ensemble** in log-odds space:

\[
F(x) = \sum_{j=1}^{N} \eta \cdot f_j(x), \quad p(x) = \sigma(F(x)) = \frac{1}{1 + e^{-F(x)}}
\]

Each tree \(f_j\) maps \(x\) to a leaf contribution. v1.0 has **N = 300** trees trained on \(O\).

### 5.2 Continued boosting update

After K additional rounds on batch \(B_t\):

\[
F_{t+1}(x) = F_t(x) + \sum_{j=N+1}^{N+K} \eta \cdot f_j(x)
\]

**Old trees remain literally unchanged** in split structure and leaf contributions from the first fit.

### 5.3 Why historical performance is NOT guaranteed

Historical retention is **not** guaranteed because:

1. **Additive margin shift:** Even if old trees are fixed, new trees change \(F(x)\) for **all** \(x\), including historical validation points. Predictions flip when \(F(x)\) crosses the logit threshold implied by `threshold=0.5`.

2. **Residual fitting on shifted batch:** New trees target residuals \(r_i = y_i - \sigma(F_t(x_i))\) on **\(B_t\)**. If \(B_t\) has different prevalence or FE distribution (Experiment F: strong prevalence–F1 correlation), new trees correct **recent** errors and may **harm** historical calibration.

3. **Class-prior / prevalence shift:** DeepURLBench block prevalence varies widely. Trees fitted on high-prevalence blocks adjust false-positive / false-negative trade-offs globally in the margin.

4. **Threshold effect:** Deployment uses **fixed 0.5** probability threshold. Small margin changes near 0.5 cause discrete FP/FN changes.

5. **Cumulative influence:** After many updates, \(F_{t+1} = F_0 + \Delta F_{\text{sum}}\). Experiment F showed **sequential δ accumulation** even when each scratch candidate passed stepwise historical gates vs the **current** deployed model. Snapshot continuation would likely **amplify** this unless a **global anchor gate** is added (§9).

**Terminology note:** This is **interference-like behaviour in the additive predictor**, not classical neural "catastrophic forgetting" (weight overwrite). Old components remain; the **combined function** changes.

### 5.4 Contrast with scratch retraining (F)

Scratch training on \(O \cup R_t\) **re-optimizes all 300 trees** on a mixed corpus each cycle. The model does not literally contain v1.0 trees; it **re-learns** a compromise surface. Snapshot continuation **preserves** v1.0 trees exactly and **layers** adaptations — different inductive bias.

---

## 6. Update-data strategy options

If snapshot adaptation were tested, define update batch \(B_t\) at train-end time \(t\).

| Option | Definition | Plasticity | Stability | Compute | Assessment |
|--------|------------|------------|-----------|---------|------------|
| **A** | Newest 500 (= H) | High recency, low volume | Risky if batch unrepresentative | Lowest | Too narrow alone |
| **B** | Latest 10,000 (= W) | Strong | Moderate | High (~approaches mini-retrain) | Defeats incremental purpose |
| **C** | Newest batch + bounded replay | Balanced | Better rehearsal | Moderate | **Recommended** |
| **D** | Full R_t + replay on scratch path | N/A for snapshot | — | — | This is Architecture G, not snapshot |

### 6.1 Recommended single strategy (pre-registration)

**Snapshot update batch:**

\[
B_t = B_t^{recent} \cup M_t^{replay}
\]

where:

- \(B_t^{recent}\) = verified adaptive samples with indices in \((t - H,\, t]\) (at most **H = 500** rows, aligned with DDAP holdout cadence)
- \(M_t^{replay}\) = **stratified reservoir sample** of size **\(M_{snap} = 2{,}000\)** from adaptive samples eligible at \(t\) that are **older than** the current RWR window (same eligibility rules as Experiment G’s \(A_{old,t}\), but smaller M because deployed trees already encode much history)

**Additional boosting rounds per update:** **K = 25** (pre-registered, ≈ 8.3% of original 300 trees)

**Hard tree budget:** stop adding trees when `num_boosted_rounds() ≥ N_max = 1{,}800` (300 + 1,500 added); thereafter require **rebase** (full scratch train on \(O \cup R_t\)) or promotion freeze — design only, not implemented.

**Rationale:**

- **500 recent rows:** matches frozen eval cadence; avoids 850k refit
- **2k replay (not 5k):** snapshot already retains 300 original trees; rehearsal is supplementary
- **K = 25:** limits growth; 98 F-scale updates without cap → 300 + 2450 = 2750 trees (manageable); with cap → sustainable
- **Not tuned on F outcomes:** H and W frozen from DDAP; M_snap and K chosen by structural ratios (H, fraction of W, fraction of N)

---

## 7. Model growth analysis

### 7.1 Baseline

- v1.0: **N₀ = 300** trees, **~0.65 MB** joblib

### 7.2 Unbounded continuation (K new trees per update)

| Updates | K=10 | K=25 | K=50 |
|--------:|-----:|-----:|-----:|
| 10 | 400 | 550 | 800 |
| 50 | 800 | 1,550 | 2,800 |
| 100 | 1,300 | 2,800 | 5,300 |
| 500 | 5,300 | 12,800 | 25,300 |

Experiment F: **~98** retrain-triggered cycles → with K=25, unbounded **N ≈ 300 + 2,450 = 2,750** trees (~2.2× v1.0 size, ~1.4 MB rough linear extrapolation).

### 7.3 Implications

| Concern | Small K, capped N_max | Unbounded K |
|---------|----------------------|-------------|
| Model size | Bounded (~2× v1.0) | Linear growth, unacceptable long-run |
| Prediction latency | Slight increase (more trees to sum) | Degrades |
| Training cost per update | **Low** (fit K rounds on ~2.5k rows) vs **~10 s on 860k** | Low per step |
| Deployment complexity | Must track tree count, enforce cap/rebase | High |

**Indefinite continued boosting without rebase is not sustainable.** Pre-register **N_max** and rebase policy.

### 7.4 Bounded approaches (conceptual, not implemented)

| Policy | XGBoost support | Notes |
|--------|-----------------|-------|
| Fixed K, tree budget N_max | Continuation API | **Recommended** |
| Periodic full rebase to scratch | Standard fit | Resets growth; hybrid architecture |
| `process_type=update` refresh | Supported, experimental | Same tree count; different semantics |
| Tree pruning | `process_type=update`, `updater=prune` | Reduces trees; not validated here |
| Learned consolidation | Not native | Research-only |

---

## 8. Stability safeguards (dual-anchor design)

Experiment F demonstrated **stepwise δ gates are insufficient**:

\[
F1_H(\text{candidate}) \geq F1_H(\text{deployed}) - \delta_{\text{step}}
\quad\text{(passed each promotion)}
\]

yet:

\[
F1_H(v1.59) \approx 0.9037 \ll F1_H(v1.0) \approx 0.9171
\]

Snapshot updates must **not** repeat this unchecked accumulation.

### 8.1 Proposed promotion gate (conceptual, for future Architecture I)

**Recent (plasticity) — unchanged from DDAP:**

\[
F1_R(\text{candidate}) > F1_R(\text{deployed})
\]

**Stepwise historical (same as F/E):**

\[
F1_H(\text{candidate}) \geq F1_H(\text{deployed}) - \delta_{\text{step}}
\]

**Global anchor (new):**

\[
F1_H(\text{candidate}) \geq F1_H(v1.0) - \delta_{\text{global}}
\]

with **leakage audit** unchanged (`overlap_count = 0`).

### 8.2 Pre-registering δ_global without F leakage

**Do NOT** set δ_global by inspecting Experiment F’s final 0.0137 degradation (that would be post-hoc).

**Acceptable pre-registration sources:**

1. **Same δ as stepwise gate:** \(\delta_{\text{global}} = \delta_{\text{step}} = 0.004945\) (Experiment E value) — interpret as "never drift more than one tolerance below original champion on validation"
2. **Bootstrap CI on v1.0 validation F1** (one-time, on frozen validation, before any adaptive experiment): half-width of 95% CI for F1, analogous to Experiment E δ derivation
3. **Fixed dissertation tolerance:** e.g. 0.01 maximum allowable drop from v1.0 — must be chosen **before** Architecture I execution, not from F outcomes

**Recommendation:** Pre-register \(\delta_{\text{global}} = 0.004945\) (same as \(\delta_{\text{step}}\)) for symmetry, **plus** report anchor-v1.0 degradation as descriptive metric regardless of gate pass.

---

## 9. Architecture comparison: F vs G vs snapshot (I)

| Criterion | **F — RWR scratch** | **G — Replay scratch** | **I — Snapshot update** |
|-----------|--------------------|-------------------------|-------------------------|
| Training | `Train(O ∪ R_t)` | `Train(O ∪ R_t ∪ M_t)` | `Update(M_t^{dep}, B_t)` |
| \|O\| per update | 850k | 850k | **0** (encoded in trees) |
| Historical knowledge | Re-learned each fit | Re-learned + replay sketch | **Fixed old trees + new trees** |
| Forgetting RWR window | Yes — discarded rows absent | Mitigated via M_t | N/A — trees persist |
| Compute / update | ~10 s, ~860k rows | ~10 s, ~865k rows | **~seconds, ~2.5k rows** (est.) |
| Model growth | Fixed 300 trees | Fixed 300 trees | **300 + tK trees** |
| Historical retention | Re-optimized; stepwise δ only | Same gate family | Old trees fixed but **margin drift** |
| Selectivity / interpretability | High (proven F/E) | Tests replay hypothesis cleanly | Lower — harder to attribute |
| Pipeline change | Baseline (exists) | Memory module only | **New trainer + tree budget** |
| Deployment realism | Periodic full retrain | Periodic full retrain | **True incremental serving story** |
| Compatibility with DDAP | Proven | Designed | Requires new candidate path + dual-anchor gate |
| Reproducibility | High | High | Must log K, booster hash, tree count |
| Risk of δ accumulation | **Observed in F** | Unknown | **Likely higher** without δ_global |

**Summary:** F and G differ on **what data** enters scratch training. Architecture I differs on **how** the model is updated (ensemble extension vs full refit). I is not a substitute for G.

---

## 10. Does snapshot adaptation remove the need for replay?

**No — not automatically.**

| Mechanism | What it preserves |
|-----------|-------------------|
| Snapshot (old trees) | Decision boundaries learned from **original O** and **past update batches** encoded in added trees |
| Replay memory M_t | **Explicit samples** from forgotten RWR window — tabular rows the model can re-fit |

A snapshot **does not** contain explicit storage of discarded adaptive URLs. It contains **compressed evidence** in tree splits/leaves. If attack patterns in \(A_{old}\) are absent from both (a) original O and (b) past update batches, **snapshot alone cannot recover them**.

Repeated updates on **recent-only** \(B_t\) can **bias** the margin toward recent prevalence (F: corr(F1, prevalence) ≈ 0.66). **Snapshot + small replay** may be safer than snapshot + recent-only — but this is a **hypothesis**, not proven.

**Scope discipline:** Test replay in G first (scratch path). If Architecture I is pursued later, pre-register **snapshot + replay batch** (§6.1) vs **snapshot + recent-only** as a secondary comparison — not both as simultaneous dissertation-critical paths.

---

## 11. Minimal feasibility test design (if warranted)

**Recommendation:** Optional, **non-blocking**, ~30 minutes. Does not replace G.

### 11.1 Purpose

Technical compatibility only — **no adaptation conclusions**.

### 11.2 Procedure (design only)

1. Load `models/archive/model_v1.0.joblib` (read-only source)
2. Record `N0 = booster.num_boosted_rounds()` (expect 300)
3. Sample **small batch** B from frozen validation or first 500 DeepURLBench rows with FE v2 (features only — no new experiment stream)
4. Train continuation:
   - `candidate = XGBClassifier(n_estimators=K, **frozen_params)`
   - `candidate.fit(X_B, y_B, xgb_model=deployed.get_booster())`
   - K = 10 (feasibility only)
5. Assert `num_boosted_rounds() == N0 + K`
6. Assert v1.0 file on disk **unchanged** (hash check)
7. Persist candidate to **temp path** only (e.g. `/tmp/snapshot_feasibility.joblib`)
8. Verify `predict_proba` shape and interface match deployed
9. Score on: (a) full historical validation, (b) batch B holdout
10. Repeat with `random_state=42` — verify deterministic tree count (allow float tie tolerance on proba)

### 11.3 Explicit non-goals

- No DDAP, no promotion, no drift loop
- No DeepURLBench full stream
- No comparison claims vs F
- No hyperparameter changes

### 11.4 Pass criteria

All of: load OK, K rounds added, v1.0 untouched, predict_proba OK, deterministic tree count.

---

## 12. Future controlled experiment outline (Architecture I — not implemented)

**Only if** feasibility passes and dissertation scope allows after G.

### 12.1 Design

**Coupled comparison** at matched DDAP evaluation points on frozen DeepURLBench (same as G Tier 1):

- **Deployed trajectory:** follow Experiment F promotion log OR independent I-run
- **F-candidate:** scratch `Train(O ∪ R_t)` (reference — can reload from F artefacts)
- **I-candidate:** `Update(deployed_snapshot, B_t)` with §6.1 batch and K=25

Evaluate both on identical \(H_t\) and historical validation.

### 12.2 Endpoints

| Tier | Metric |
|------|--------|
| **Primary** | Paired mean \(\Delta F1_R = F1_R(I) - F1_R(F)\) across saturated-window evals |
| Secondary | Volatility (std, adjacent \|ΔF1\|), low-F1 block rate |
| Secondary | \(F1_H\) vs v1.0, max degradation, δ_global pass rate |
| Secondary | Category C1–C4 FE memory strata (reuse G instrumentation) |
| Operational | Tree count, model MB, update wall time, inference ms/batch |
| **Not success** | Promotion count |

### 12.3 Primary endpoint assessment

Paired mean recent F1 difference is **correct** for plasticity comparison (mirrors G design). Add **co-primary or strong secondary:** anchor-v1.0 historical F1 (δ_global pass/fail rate) because F showed stepwise gates fail globally.

---

## 13. Research terminology

| Term | Apply to A–F pipeline? | Notes |
|------|------------------------|-------|
| **Adaptive retraining** | ✅ Yes | Periodic batch refit on growing verified stream |
| **Batch incremental learning** | ✅ Careful yes | New batches incorporated via full or windowed retrain |
| **Continued gradient boosting** | ❌ Not currently | Would apply to Architecture I only |
| **Online learning** | ❌ No | No single-pass stream learner |
| **Continual learning** | ⚠️ Partial | Sequential model updates, but batch DDAP not continual-learning benchmark |
| **Replay / rehearsal** | ⚠️ G only (designed) | M_t explicit rehearsal; not in F |
| **Concept drift adaptation** | ✅ Yes | Drift-triggered retrains + DDAP promotion |
| **True incremental XGBoost** | ❌ Until I | Requires continuation API + tree budget |

**If Architecture I implemented, call it:**

> *"Snapshot-based continued batch boosting with optional rehearsal, evaluated under the frozen DDAP protocol."*

Do **not** call it "online phishing detection."

---

## 14. Risks and threats to validity

| Risk | Severity | Mitigation |
|------|----------|------------|
| Margin drift despite fixed old trees | High | δ_global anchor; report v1.0 F1 always |
| Prevalence-driven F1 swings on DeepURLBench | High | Prevalence-stratified analysis; fixed H blocks |
| Tree ensemble unbounded growth | Medium | N_max cap + rebase policy |
| Refresh/update API experimental | Medium | Prefer continued boosting for v1; document separately |
| sklearn `clone()` accidentally used | Medium | Separate code path; code review |
| Confounding G and I simultaneously | High | **Run G first**; I only after |
| Feasibility test mistaken for results | Medium | Isolate under `reports/snapshot_feasibility/` |
| Hyperparameter mismatch on continuation | Medium | Freeze all params; K only is "new" |
| FE v2 collision | Medium | Same as F/G — diagnostic categories only |

---

## 15. Relationship to Experiment G

| Question | G (designed) | Snapshot (I) |
|----------|--------------|--------------|
| Hypothesis | RWR discards useful **rows** | Scratch refit wasteful; **trees** can be extended |
| Changes training data? | Yes (adds M_t) | No O refit; different update operator |
| Tests forgetting? | Directly | Indirectly |
| Implementation effort | Moderate (memory module) | Moderate (new trainer + caps + gates) |
| Dissertation narrative | Natural F follow-up | New architecture chapter |

**G should not be replaced** by snapshot work. They are **orthogonal** experiments.

---

## 16. Final decision

### **5 — RUN G FIRST, SNAPSHOT AS FUTURE WORK**

### Evidence-based reasoning

1. **G is designed, motivated, and scoped** — tests the specific RWR-forgetting hypothesis with one knob (M=5000) on a frozen protocol. Experiment F artefacts already suggest ~7.6% holdout FE vectors sit in `old_not_R` territory.

2. **Snapshot adaptation is technically possible** (XGBoost 3.3.0 `xgb_model` continuation) but **not scientifically equivalent** to G. It changes the **update operator**, not just the training corpus.

3. **Historical stability risk is higher** for snapshot continuation without δ_global — F already showed scratch retraining with stepwise gates accumulates −0.0137 F1 from v1.0 across 59 promotions.

4. **Dissertation closure:** A–F + G completes the adaptive-learning causal chain on **scratch retraining**. Architecture I is valuable **future work** or an engineering appendix, not a prerequisite to answer the replay-forgetting question.

5. **Scope and time:** G-dev (~20 min) + full G (~43 min) is bounded. Full Architecture I experiment is a **second major experiment** (~design + implementation + run + notebook 13).

6. **Optional parallel activity:** Minimal snapshot **feasibility test** (§11) may run in ~30 min **without delaying G-dev** — but it does not change the decision to prioritize G.

### What we explicitly do NOT recommend

- **4 — Replace G with snapshot** — different hypothesis; would leave replay-forgetting untested
- **2 — Not worth pursuing** — too strong; continuation is viable for future engineering
- **1 — Not suitable** — incorrect; API supports continuation with caveats

---

## Appendix A — Code reference index

| Topic | Location |
|-------|----------|
| XGB factory | `src/ml/baselines.py:166–208` |
| Champion params | `src/ml/adaptive/retraining_engine.py:57–66` |
| Scratch candidate train | `retraining_engine.py:326–343` |
| Clone before fit | `src/ml/train_eval.py:250–261` |
| RWR window | `src/ml/adaptive/rwr.py:27–74` |
| DDAP training frame | `src/ml/adaptive/ddap.py:253–264` |
| Experiment F loop | `src/ml/experiment_f.py:504–516` |
| Model persist/load | `src/ml/adaptive/version_manager.py:244, 281–297` |
| v1.0 metadata | `models/archive/metadata_v1.0.json` |
| Champion bundle | `models/tuned/XGBoost/model_bundle.json` |

---

## Appendix B — Experiment F statistics relevant to this investigation

| Metric | Value |
|--------|------:|
| Candidate recent F1 mean ± std | 0.319 ± 0.176 |
| Blocks with candidate F1 < 0.20 | 26 / 97 |
| corr(candidate F1, prevalence) | +0.664 |
| v1.0 → v1.59 historical F1 | 0.9171 → 0.9037 |
| Retrain cycles | ~98 |
| Mean holdout FE in old-not-R (full window) | ~7.6% |

---

*End of investigation report. No implementation performed.*
