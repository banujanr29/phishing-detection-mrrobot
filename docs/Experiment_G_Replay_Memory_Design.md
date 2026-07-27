# Experiment G — Bounded Adaptive Replay Memory: Design Document

**Status:** Design only — **NOT implemented, NOT executed, NOT pre-registered for execution**  
**Date:** 2026-07-25  
**Author:** Research design (derived from repository inspection)  
**Predecessor:** Experiment F (external DDAP validation on frozen DeepURLBench)  
**Positioning:** Causal follow-up to the bounded-window forgetting limitation identified after Experiment F

---

## 0. Document purpose

This document specifies Experiment G mathematically and experimentally. It is based on inspection of:

- `src/ml/experiment_f.py`, `src/ml/adaptive/ddap.py`, `src/ml/adaptive/rwr.py`, `src/ml/adaptive/retraining_engine.py`
- Persisted artefacts under `reports/experiment_f/`
- Experiment E post-mortem under `reports/experiment_e/dev/promotion_postmortem/`
- Notebooks 10–12 and Project Report v15

**No code, artefacts, or experiment configurations are modified by this document.**

---

## 1. Verified current Experiment F training behaviour

### 1.1 Candidate corpus construction

At each drift-triggered retrain cycle with train-end global index `t`, Experiment F builds the candidate training corpus as follows.

**Step 1 — Eligible adaptive pool**

`DDAPRegistry.training_eligible_samples(t)` returns all verified stream samples with:

- `global_stream_index ≤ t`, and
- index **not** inside any **unevaluated** pending holdout block

```166:175:src/ml/adaptive/ddap.py
    def training_eligible_samples(self, train_end_global_index: int) -> list[VerifiedStreamSample]:
        """Return adaptive samples eligible for candidate training at ``train_end``."""
        eligible: list[VerifiedStreamSample] = []
        for sample in self.samples:
            if sample.global_stream_index > train_end_global_index:
                continue
            if self._is_holdout_for_unevaluated_pending(sample.global_stream_index):
                continue
            eligible.append(sample)
        return eligible
```

**Step 2 — Recent window RWR slice**

`DDAPRegistry.build_rwr_training_frame(t, W=10_000)` converts eligible samples to a frame and applies `select_recent_adaptive_window`:

```253:264:src/ml/adaptive/ddap.py
    def build_rwr_training_frame(
        self,
        train_end_global_index: int,
        rwr_window_size: int,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        eligible = self.training_eligible_samples(train_end_global_index)
        frame = self.samples_to_frame(eligible)
        windowed, audit = select_recent_adaptive_window(frame, rwr_window_size)
        ...
        return windowed, audit
```

```60:74:src/ml/adaptive/rwr.py
    used = min(int(window_size), total)
    start = total - used
    end = total - 1
    windowed = adaptive_df.iloc[start:total].reset_index(drop=True)
```

So when `|eligible| > W`, only the **last W=10,000** eligible adaptive rows are retained. Older eligible rows are **discarded from candidate training**.

**Step 3 — Combine with original corpus**

Experiment F passes the windowed frame to `RetrainingEngine.train_candidate_model`:

```505:516:src/ml/experiment_f.py
                rwr_frame, rwr_audit = registry.build_rwr_training_frame(
                    global_index,
                    config.rwr_window_size,
                )
                training_ids = frozenset(rwr_frame["prediction_id"].astype(str).tolist())
                rwr_train = rwr_frame.drop(columns=["prediction_id", "url"], errors="ignore")
                candidate_result = engine.train_candidate_model(
                    original_training_df=train_df,
                    adaptive_dataset_df=rwr_train,
                    ...
                )
```

```223:223:src/ml/adaptive/retraining_engine.py
        combined = pd.concat([original, adaptive], ignore_index=True)
```

**Confirmed corpus:**

\[
T_t = O \cup R_t, \quad |R_t| = \min(W,\; |A_{elig}(t)|), \quad W = 10{,}000
\]

where \(O\) is the frozen original training CSV (`datasets/ml/train.csv`, **850,868 rows**).

### 1.2 When samples leave the recent window

**Yes — they are completely absent from later candidate fits.**

Once `|A_elig}(t)| > 10{,}000`, each subsequent cycle drops the oldest eligible adaptive rows from \(R_t\).

Persisted evidence from `reports/experiment_f/training_windows.csv`:

| Cycle (approx.) | train_end | adaptive_total | window_start | window_end | Rows discarded from RWR |
|----------------|----------:|---------------:|-------------:|-----------:|------------------------:|
| 1 | 499 | 500 | 0 | 499 | 0 |
| 21 | ~10,499 | ~10,500 | 0 | ~10,499 | 0 |
| 54 | 26,999 | 27,000 | 17,000 | 26,999 | 17,000 |
| 100 | 49,999 | 50,000 | 40,000 | 49,999 | 40,000 |

At the final evaluation, **40,000 verified adaptive rows exist in cumulative history but only 10,000 are used for training**. The other 30,000 are stored in the registry but excluded from \(R_t\).

### 1.3 Candidate model training mode

**Candidates are trained from scratch.** No deployed booster state is reused.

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

```250:261:src/ml/train_eval.py
    estimator = clone(model)
    ...
    estimator.fit(X_train, y)
```

Each candidate is a **new** `XGBClassifier` fit on \(T_t\). There is no warm-start from the deployed model or prior candidate.

**Implication for H_G:** Any adaptive pattern represented **only** in rows outside \(R_t\) is not directly available to the tree ensemble unless similar patterns reappear inside \(R_t\) or exist in \(O\). This makes the forgetting hypothesis **mechanistically plausible**, though not proven.

### 1.4 Cumulative adaptive history storage

**Yes — full cumulative history is retained in memory**, even when not used for candidate training.

- `DDAPRegistry.samples` append-only list of all verified samples (`append_verified_sample`)
- `src/ml/adaptive/rwr.py` module docstring explicitly states: *"Storage retains the full cumulative adaptive history. Candidate training uses only the most recent W verified samples."*

Experiment A used a parallel pattern via `AdaptiveDatasetManager` with `original_train UNION entire_adaptive_dataset` (`src/ml/nb09_experiment.py`).

Experiment F **stores everything, trains on the tail only**.

---

## 2. Motivation

Experiment F validated that frozen DDAP **can** promote on an independent external stream (59/97 evaluations, zero leakage). It also exposed two coupled limitations:

1. **High promotion churn and cumulative historical drift** — final historical F1 fell from 0.9171 (v1.0) to 0.9037 (v1.59) despite per-step δ gates passing against the *current* deployed model.
2. **Volatile recent holdout performance** — candidate recent F1 ranged widely across 500-row blocks (see §3).

Experiment D established that RWR improves recency versus Experiment A's full adaptive history, which suffered from **old-tier dominance**. Experiment G must therefore **not** restore unbounded cumulative history.

The new hypothesis is narrower: **RWR may discard useful older adaptive signal entirely**, and a **small bounded replay memory** might recover representation of recurring attack patterns without recreating Experiment A's dominance pathology.

This is a **mechanistic follow-up** to post-F analysis, not a general retuning exercise.

---

## 3. Preliminary evidence from Experiment F artefacts (non-causal)

The following uses **persisted F outputs only**. Correlations are exploratory; **causality is not claimed**.

### 3.1 Recent performance volatility (confirmed)

From `reports/experiment_f/dual_distribution_comparison.csv` (97 evaluations):

| Metric | Candidate recent F1 | Deployed recent F1 |
|--------|--------------------:|-------------------:|
| Mean | 0.319 | 0.312 |
| Std dev | **0.176** | **0.171** |
| Blocks with F1 < 0.20 | 26 / 97 (26.8%) | 25 / 97 |
| Blocks with F1 < 0.30 | 49 / 97 (50.5%) | — |
| Mean adjacent-block \|ΔF1\| | **0.146** | — |
| Max adjacent-block \|ΔF1\| | **0.479** | — |

Recent F1 is **strongly prevalence-linked**:

- corr(candidate F1, holdout prevalence) ≈ **+0.664**
- corr(deployed F1, holdout prevalence) ≈ **+0.639**

So volatility is partly explained by shifting block prevalence on DeepURLBench — not solely window forgetting.

### 3.2 Window-forgetting exposure (confirmed)

For the **78 evaluations** where `adaptive_total_count ≥ 10,000`:

- Up to **39,500** adaptive rows exist outside \(R_t\) at late-stream evaluations
- Window discard grows linearly after index ~10,500

### 3.3 FE-vector memory categories (exploratory, full-window evals)

Using frozen stream FE v2 tuples + `training_windows.csv` + feature cache (read-only recomputation):

| Holdout FE-vector category (mean share across holdout blocks) | Mean fraction |
|----------------------------------------------------------------|--------------:|
| Present in current \(R_t\) | 30.4% |
| Seen in older adaptive history but **not** in current \(R_t\) | **7.6%** |
| Never seen in any prior adaptive history | **61.9%** |

Exploratory correlations with candidate recent F1 (n=78 full-window evals):

| Predictor | corr with candidate recent F1 |
|-----------|------------------------------:|
| Fraction holdout FE in older-but-not-R | +0.36 |
| Fraction holdout FE never in adaptive | −0.24 |
| Count of discarded adaptive rows | +0.18 |

**Interpretation (hypothesis-generating only):**

- A non-trivial fraction of holdout FE vectors (**7.6%** on average) appear in adaptive history but **outside** the current 10k window — these are exactly the vectors replay memory would target.
- Most holdout vectors (**61.9%**) never appeared in adaptive history at all; replay cannot help those except indirectly.
- Single-evaluation per-category F1 example (eval `2b635b36…`): `in_R` F1=0.615, `old_not_R` F1=0.217, `never_seen` F1=0.171 — suggests category splits are **meaningful**, but N per category varies.

### 3.4 Existing FE seen/unseen analysis (train-origin only)

`reports/experiment_f/fe_seen_unseen_analysis.csv` aggregates by **original-train** FE exposure, not RWR memory:

| Segment | n (pred rows) | Candidate F1 |
|---------|--------------:|-------------:|
| FE seen in original train | 13,577 | 0.295 |
| FE unseen in original train | 34,923 | 0.390 |

This does **not** test replay memory; Experiment G needs **R/M-specific** categorisation (§6.7).

### 3.5 Artefact gaps for full pre-F analysis

Existing F artefacts **do not** persist, per evaluation:

- FE-vector set of \(R_t\)
- FE-vector set of \(A_{old,t}\)
- Per-holdout-row memory category labels
- Counterfactual G candidate predictions

**Experiment G must instrument these at execution time** (§10).

---

## 4. Research question

> Does retaining a **bounded replay memory** of older adaptive samples improve **temporal robustness** of DDAP candidate models compared with **recent-window-only** retraining, without recreating the **historical-dominance** failure mode of Experiment A?

"Temporal robustness" is operationalised via pre-registered endpoints in §8 (recent F1, volatility, low-F1 block frequency, persistence, and feature-memory strata) — **not** via promotion count alone.

---

## 5. Hypothesis

**H_G (primary):** Because Experiment F candidates are retrained from scratch on \(O \cup R_t\) only, adaptive observations that fall out of the 10,000-row window may carry useful label–feature associations that are lost. Adding a bounded replay set \(M_t \subset A_{old,t}\) will improve candidate quality on future holdout blocks relative to Experiment F, especially on holdout rows whose FE vectors appear in \(A_{old,t}\) but not in \(R_t\).

**Secondary expectations (not required for support):**

1. Reduced block-to-block volatility in candidate recent F1
2. Fewer catastrophic low-F1 blocks (F1 < 0.20 / 0.30)
3. Improved persistence of promoted gains (if independent G run is performed)
4. Historical F1 degradation vs v1.0 **no worse than** Experiment F (or improved)

**Null hypothesis H₀:** \(M_t = \emptyset\) and \(M_t \neq \emptyset\) yield equivalent candidate recent performance and volatility at matched evaluation points.

---

## 6. Mathematical formulation

### 6.1 Sets and indices

| Symbol | Definition |
|--------|------------|
| \(O\) | Frozen original training corpus, \|O\| = 850,868 |
| \(S_t\) | All verified stream samples observed up to train-end time \(t\) |
| \(A_{elig}(t)\) | Adaptive samples eligible for training (exclude future + active unevaluated holdouts) |
| \(H_t\) | Next holdout block, indices \((t+1, \ldots, t+H)\), \(H=500\) |
| \(W\) | Recent window size = 10,000 |
| \(M\) | Replay memory capacity (pre-registered, §7) |

Chronological order on \(A_{elig}(t)\) is the verified insertion order (Experiment F `DDAPRegistry.samples` order, equivalent to frozen stream index order).

### 6.2 Recent window

\[
R_t = \{ s \in A_{elig}(t) : \text{rank}(s) > |A_{elig}(t)| - W \}
\]

|R_t| = min(W, |A_elig(t)|).

### 6.3 Older adaptive pool

\[
A_{old,t} = A_{elig}(t) \setminus R_t
\]

### 6.4 Replay memory (proposed)

\[
M_t = \text{StratifiedSample}(A_{old,t}, M, \text{seed}=42)
\]

with \(|M_t| = \min(M, |A_{old,t}|)\).

### 6.5 Candidate training corpus (Experiment G)

\[
T_t^{G} = O \cup R_t \cup M_t
\]

Experiment F baseline (unchanged):

\[
T_t^{F} = O \cup R_t
\]

**Key constraint:** \(M_t \subseteq A_{old,t}\) — no future rows, no holdout rows, no samples from \(R_t\).

### 6.6 Candidate models

Both candidates trained from scratch:

\[
\theta_t^{F} = \text{TrainXGBoost}(T_t^{F}), \quad
\theta_t^{G} = \text{TrainXGBoost}(T_t^{G})
\]

Same hyperparameters, same `random_state=42`, no PPAW.

### 6.7 Holdout FE-vector memory categories (evaluation strata)

For each holdout row \(x \in H_t\) with FE vector \(v(x)\):

| Category | Condition |
|----------|-----------|
| **C1 — in\_R** | \(v(x) \in \mathcal{V}(R_t)\) |
| **C2 — replay\_only** | \(v(x) \notin \mathcal{V}(R_t)\) but \(v(x) \in \mathcal{V}(M_t)\) |
| **C3 — old\_not\_memory** | \(v(x) \in \mathcal{V}(A_{old,t})\), not in C1 or C2 |
| **C4 — never\_adaptive** | \(v(x) \notin \mathcal{V}(A_{elig}(t))\) |

where \(\mathcal{V}(\cdot)\) maps a sample set to its FE v2 tuple set.

**H_G predicts largest gains in C2 and possibly C3**, not C4.

### 6.8 DDAP promotion (if independent G deployment run)

Promotion rule **unchanged** from F:

\[
\text{PROMOTE}_t \iff
(\text{IDs}(T_t)\cap \text{IDs}(H_t) = \emptyset)
\land (F1_{\text{recent}}^{cand} > F1_{\text{recent}}^{dep})
\land (F1_{\text{hist}}^{cand} \geq F1_{\text{hist}}^{dep} - \delta)
\]

with \(\delta = 0.004945\). Only the **candidate training corpus** changes.

---

## 7. Replay-memory algorithm (proposed)

### 7.1 Algorithm: Stratified chronological reservoir (SCR)

**Input:** eligible adaptive frame `A_elig(t)` ordered by `global_stream_index`, window size W, memory size M, seed 42  
**Output:** `(R_t, M_t, audit dict)`

1. Split `A_elig(t)` into prefix `A_old` (first `max(0, n-W)` rows) and suffix `R_t` (last `min(W,n)` rows).
2. If `|A_old| = 0`: set `M_t = ∅`.
3. Else compute class counts of `A_old` (labels 0/1).
4. Allocate memory slots per class:
   \[
   M_1 = \lfloor M \cdot n_1 / |A_{old}| \rfloor, \quad M_0 = M - M_1
   \]
   (ensure at least one slot per present class when M ≥ 2 and both classes exist).
5. For each class \(c\), run **deterministic reservoir sampling** over `A_old` rows of class \(c\) in chronological order with capacity \(M_c\) and RNG seed `hash(seed, t, c)`.
6. Set `M_t` to the union of class reservoirs.
7. Assert `M_t ∩ R_t = ∅` by prediction_id.

**Why reservoir sampling:** Classic Vitter reservoir gives a uniform random subset of fixed size from a stream in one pass, deterministic given seed. Stratification preserves phishing prevalence in memory closer to \(A_{old,t}\) than naive uniform sampling would — important because F1 on low-prevalence blocks is fragile.

**Why resample each cycle (not persistent buffer):** Simpler leakage audit, reproducible from `(A_elig(t), W, M, seed)`, no hidden path dependence. Older adaptive rows remain eligible for selection whenever they stay in \(A_{old,t}\).

**Alternative rejected for v1:** FIFO queue of dropped-from-R rows only — less representative of full forgotten pool; deferred to future work if G succeeds.

### 7.2 Evolution over time

| Phase | \|A_elig\| | R_t | A_old | M_t |
|-------|------------|-----|-------|-----|
| Early | ≤ W | all eligible | ∅ | ∅ |
| Mid | W < n < W+M | last W | prefix n−W | all of A_old (|A_old| < M) |
| Late | n ≥ W+M | last W | prefix n−W | reservoir M from A_old |

As stream progresses, \(A_{old,t}\) grows and replay becomes a **compressed sketch** of forgotten adaptive history.

### 7.3 Memory size recommendation

**Pre-register M = 5,000.**

| Corpus | Adaptive rows in candidate training | vs \|O\| |
|--------|-------------------------------------|---------|
| Experiment A (late stream) | up to ~50,000 (all history) | ~5.9% |
| Experiment F | 10,000 (RWR only) | ~1.2% |
| **Experiment G** | **15,000** (10k + 5k) | **~1.8%** |

**Justification for M = 5,000 (single size, no sweep):**

1. **Recency dominance preserved:** \( |R_t| / |M_t| = 2:1 \). Recent signal outweighs replay — avoids Experiment A's failure mode where old tiers dominated.
2. **Same order as H:** M = 10 × H = 5,000 links memory to holdout block scale without tuning on outcomes.
3. **Bounded vs discarded pool:** At stream end, |A_old| ≈ 40,000; M samples 12.5% of forgotten pool — enough to represent recurring FE vectors (mean holdout-in-old-not-R FE share ≈ 7.6%) without approaching full-history retraining.
4. **Compute budget:** +50% adaptive rows vs F (10k→15k); combined training ~856k rows — acceptable given F runtime ≈ 43 min.
5. **Not data-snooped:** 5,000 was proposed a priori in the research brief; this assessment confirms it is scientifically reasonable, not optimised on F outcomes.

**Do not sweep** {2,500, 5,000, 10,000} in the primary experiment.

---

## 8. Frozen components (Experiment G)

Only **adaptive-memory construction** changes. The following remain **identical to Experiment F**:

| Component | Frozen value |
|-----------|--------------|
| External stream | `data/external/deepurlbench/deepurlbench_external_frozen.parquet` |
| Stream SHA-256 | `496adde22e57a4f7e5f0e90d5f534f2de4d47b6b701775b5fd6b80fe257e8640` |
| Chronological ordering | `first_seen` asc, `source_row_index` asc |
| Starting deployed model | v1.0 original supervised champion |
| FE contract | `fe_v2_canonical`, matrix v2, 18 features |
| URL normalisation | existing `normalize_url()` |
| Model family / hyperparams | XGBoost NB07 champion |
| Original training corpus | `datasets/ml/train.csv` |
| W | 10,000 |
| H | 500 |
| δ | 0.004945 |
| Threshold | 0.5 |
| Drift detector + thresholds | unchanged |
| DDAP dual evaluation worlds | recent holdout + historical validation |
| Promotion rule | unchanged |
| Leakage requirement | overlap_count = 0 |
| PPAW | OFF |
| PhiUSIIL history in training | excluded |
| Random seed | 42 (where applicable) |

---

## 9. Leakage controls

### 9.1 Required assertions (every evaluation)

Using stable `prediction_id` (Experiment F protocol):

\[
\text{IDs}(R_t) \cap \text{IDs}(H_t) = \emptyset
\]
\[
\text{IDs}(M_t) \cap \text{IDs}(H_t) = \emptyset
\]
\[
\text{IDs}(T_t^{G}) \cap \text{IDs}(H_t) = \emptyset
\]

If any overlap > 0: evaluation **INVALID**, promotion **prohibited**, logged to `leakage_audit.csv`.

### 9.2 Temporal constraints

- \(M_t\) sampled only from \(A_{old,t}\), which excludes all samples with index > t and all samples in active unevaluated holdouts.
- Reservoir sampling iterates \(A_{old,t}\) in chronological order — **no future rows exist in the set by construction**.
- FE vectors are **not** used for sample selection — only for post-hoc stratified analysis.

### 9.3 No validation/test leakage into memory

- Original validation/test URLs already removed from external stream (F freeze policy).
- Validation set used **only** for World B evaluation, never for replay selection.

---

## 10. Fair F-vs-G comparison design

### 10.1 Recommended two-tier design

**Tier 1 — Coupled counterfactual (primary, mandatory):**

At each DDAP evaluation point on the **frozen F stream timeline**:

1. Fix deployed model version to Experiment F's historical deployed path (or re-derive from F logs).
2. Train **both** \(\theta_t^{F}\) and \(\theta_t^{G}\) on the same eligible pool.
3. Evaluate **both** on the **same** \(H_t\) and historical validation set.
4. Record paired metrics; **F deployment trajectory unchanged** (G is counterfactual).

This gives perfectly matched paired comparisons without promotion-path confounding.

**Tier 2 — Independent G run (secondary, optional):**

Full Experiment G with G candidates eligible for promotion under the frozen DDAP rule. Compare churn, final version, historical drift vs F.

**Pre-registration should prioritise Tier 1** for hypothesis testing; Tier 2 for operational/adaptive-system behaviour.

### 10.2 Comparison dimensions (all at matched eval_id t)

| Dimension | Metrics |
|-----------|---------|
| **A. Recent performance** | candidate/deployed recent F1; ΔRecent F1; paired Δ(F1_G − F1_F) |
| **B. Absolute recent** | mean/median candidate F1; count blocks F1 < 0.20 / 0.30 |
| **C. Volatility** | std(F1_cand); mean \|F1_t − F1_{t−1}\|; MAD or IQR |
| **D. Historical retention** | historical F1; Δhist vs v1.0; max degradation |
| **E. Promotion behaviour** | promotions, rate, model churn (Tier 2 only) |
| **F. Persistence** | promoted vs replaced on future blocks (Tier 2; reuse F persistence methodology) |
| **G. Feature-memory** | F1 within categories C1–C4 (§6.7) for both candidates |

---

## 11. Primary and secondary endpoints (pre-registration)

### 11.1 Primary endpoint

**Paired mean candidate recent F1 difference (Tier 1, counterfactual):**

\[
\bar{\Delta}_{pair} = \frac{1}{|\mathcal{T}|}\sum_{t \in \mathcal{T}}
\left(
F1_{\text{recent}}(\theta_t^{G}, H_t)
-
F1_{\text{recent}}(\theta_t^{F}, H_t)
\right)
\]

where \(\mathcal{T}\) is the set of valid DDAP evaluation times with \(|A_{elig}(t)| \geq W\) (window fully saturated, replay hypothesis applicable).

**Rationale:** Directly tests whether replay improves plasticity on identical holdout blocks — the core of H_G. Not promotion count.

**Primary uncertainty quantification:** Paired bootstrap 95% CI on per-evaluation F1 differences (B=2000, seed=42), identical holdout rows resampled.

### 11.2 Secondary endpoints

| ID | Endpoint | Direction supporting H_G |
|----|----------|--------------------------|
| S1 | Std dev of candidate recent F1 | G < F |
| S2 | Mean adjacent-block \|ΔF1\| | G < F |
| S3 | Count evaluations with candidate F1 < 0.20 | G < F |
| S4 | Count evaluations with candidate F1 < 0.30 | G < F |
| S5 | Mean candidate F1 on category C2 (replay_only) | G > F |
| S6 | Mean candidate F1 on category C3 (old_not_memory) | G > F |
| S7 | Max historical F1 degradation vs v1.0 (Tier 2) | G ≤ F |
| S8 | Persistence positive rate (Tier 2) | G ≥ F |

### 11.3 Pre-registered success / failure criteria

**SUPPORT H_G** (all must hold):

1. \(\bar{\Delta}_{pair} > 0\) and paired bootstrap 95% CI excludes 0 at lower bound
2. **Non-inferior volatility:** S1_G ≤ S1_F + 0.02 (guard against trading mean for chaos)
3. **Historical safety (Tier 2 if run):** max hist degradation vs v1.0 ≤ F degradation + δ

**PARTIAL SUPPORT:**

- Primary endpoint positive but CI includes 0, **or**
- Primary positive but volatility worsens beyond guard, **or**
- Primary null but S5/S6 show consistent C2/C3 advantage (≥60% of evals with G > F in C2)

**FAIL TO SUPPORT H_G:**

- \(\bar{\Delta}_{pair} \leq 0\) with CI excluding meaningful positive values, **and**
- No consistent C2/C3 advantage

**Explicitly NOT success criteria:**

- More promotions than F
- Higher final model version number
- Lower rejection rate

---

## 12. Recommended run size

### 12.1 G-dev first (mandatory)

**Chronological prefix: first 25,000 rows** of `deepurlbench_external_frozen.parquet`.

**Selection rule:** `stream_index ∈ [0, 24999]` — fixed before execution, independent of F1 outcomes.

**Why 25,000:**

| Property | Value |
|----------|-------|
| Approx. drift cycles | ~50 |
| Evaluations (est.) | ~48 |
| Evaluations with \|A_elig\| ≥ W | ~30 |
| Max discarded adaptive at prefix end | 15,000 |
| Replay differs from F | yes, once \|A_old\| > 0 |
| Runtime estimate | ~20 min (coupled dual-candidate) |

Smaller prefixes (e.g. 10k) leave too few saturated-window evaluations; 25k is the **smallest round size** giving meaningful replay exposure without outcome-based selection.

### 12.2 Full G (if G-dev passes leakage + sanity)

**Full frozen stream: 50,241 rows** — identical to Experiment F for dissertation-comparable external validation.

Runtime estimate: ~60–90 min coupled; ~45–60 min independent G-only (similar to F).

---

## 13. Artefact and notebook plan (future implementation)

### 13.1 Notebook

`notebooks/13_experiment_g_replay_memory.ipynb`

Must load persisted artefacts only when opened post-execution (no retraining on open). Sections:

1. Motivation and H_G  
2. Verified F training behaviour summary  
3. Pre-registration and frozen parameters  
4. SCR replay algorithm  
5. Leakage audit  
6. Coupled F vs G paired results  
7. Primary endpoint + bootstrap CI  
8. Volatility and low-F1 blocks  
9. FE memory categories C1–C4  
10. Historical retention (Tier 2)  
11. Promotion / persistence comparison  
12. Threats to validity  
13. Verdict (SUPPORT / PARTIAL / FAIL)  
14. Stop rule confirmation  

### 13.2 Report directory

`reports/experiment_g/`

| Artefact | Purpose |
|----------|---------|
| `preregistration.md` | Frozen before execution |
| `configuration.json` | M=5000, SCR spec, seed, tier design |
| `paired_comparison.csv` | eval_id, F1_F, F1_G, delta, categories |
| `memory_audit.csv` | \|R_t\|, \|M_t\|, \|A_old\|, prevalence M_t |
| `leakage_audit.csv` | R/H, M/H, T/H overlaps |
| `volatility_summary.json` | S1–S4 |
| `feature_memory_analysis.csv` | C1–C4 per eval |
| `bootstrap_primary.json` | Primary CI |
| `promotion_events.csv` | Tier 2 only |
| `historical_stability.csv` | Tier 2 |
| `persistence_analysis.csv` | Tier 2 |
| `experiment_summary.md` | Verdict |
| `figures/*.png` | Dissertation figures |

### 13.3 Minimum figures

1. SCR algorithm diagram (R_t, A_old, M_t)  
2. \|M_t\| and replay prevalence over stream  
3. Paired Δ candidate recent F1 (G − F)  
4. F1 trajectory overlay F vs G  
5. Volatility comparison (box/violin)  
6. Category C1–C4 F1 comparison  
7. Low-F1 block frequency  
8. Historical F1 vs version (Tier 2)  

---

## 14. Threats to validity

| Threat | Mitigation |
|--------|------------|
| Prevalence-driven F1 volatility | Report prevalence per block; include prevalence-adjusted exploratory analysis; stratify by prevalence quartile |
| FE v2 collisions | Category analysis uses tuples; report collision rate; do not over-interpret single-feature semantics |
| 71.8% unseen FE vectors | H_G cannot help C4; primary endpoint averaged over all blocks — document C4 share |
| Coupled vs independent design | Tier 1 for hypothesis; Tier 2 for deployment behaviour — do not conflate |
| Sequential δ accumulation (F showed this) | Tier 2 must track anchor-v1.0 degradation, not just stepwise gate |
| Replay size chosen without sweep | M=5,000 justified structurally (§7.3); acknowledge as limitation |
| Two-day external window | Same limitation as F; G tests memory mechanism, not long-horizon calendar generalisation |
| Scratch retraining | Even with replay, trees relearn from tabular data — not guaranteed to recover forgotten boundaries |
| Compute randomness | Fixed seeds; record XGBoost version |

---

## 15. Scientific positioning vs A / D / E / F

| Experiment | Adaptive corpus | Promotion gate | Scientific role |
|------------|-----------------|----------------|-----------------|
| **A** | \(O \cup\) all adaptive history | Validation F1 only | Baseline; old-tier dominance; 0 promotions |
| **D** | \(O \cup R_t\) (RWR introduced) | Validation F1 only | Recency fix; still 0 promotions |
| **E** | \(O \cup R_t\) + DDAP | Dual-world recent + δ | Internal DDAP development; 9 promotions |
| **F** | \(O \cup R_t\) + frozen DDAP | Same (external) | External validation; 59 promotions; forgetting exposed |
| **G** | \(O \cup R_t \cup M_t\) + same DDAP | Same (only memory changes) | **Tests bounded replay as fix for RWR forgetting** |

Experiment G is **not** a return to A (M ≪ full history and recency-dominated). It is **not** DDAP retuning (δ, W, H frozen). It is **not** external re-validation (same frozen stream). It is a **single-knob causal extension** of F's training corpus.

---

## 16. Stop rule — closing the URL research programme

After Experiment G (G-dev + full G if executed):

1. **No Experiment H/I** — regardless of outcome.  
2. Document final adaptive-learning verdict in dissertation using A→G chain.  
3. Archive reproducibility manifest for G (if run).  
4. If H_G supported: discuss replay as optional production extension — **not** implement without separate engineering milestone.  
5. If H_G failed: conclude RWR-only external adaptation is sufficient evidence; forgetting hypothesis not supported on DeepURLBench.  
6. Either outcome closes the **URL adaptive-learning research question**; remaining work is dissertation writing and optional deployment/FastAPI (out of scope).

---

## 17. Final recommendation

### **RUN SMALL G-DEV FIRST → then FULL G (coupled Tier 1 + optional Tier 2)**

**Reasoning:**

| Criterion | Assessment |
|-----------|------------|
| Hypothesis mechanistically plausible? | **Yes** — scratch retraining + confirmed RWR discard |
| Preliminary F evidence? | **Suggestive, not causal** — 7.6% holdout FE in old-not-R; high volatility |
| Risk of another open-ended experiment? | **Low** — single knob M, frozen everything else, stop rule defined |
| G-dev cost | **~20 min** — validates SCR, leakage, instrumentation |
| Full G cost | **~1 hr** — acceptable for final experiment |
| Alternative (skip G)? | Leaves forgetting hypothesis untested — weak dissertation closure |

**Do NOT run G if G-dev shows:**

- Any leakage assertion failure  
- SCR implementation cannot guarantee \(M_t \cap R_t = \emptyset\)  
- Coupled F metrics do not exactly reproduce F artefacts (regression guard)

**Do NOT tune M, δ, W, or H based on G-dev outcomes.**

---

## Appendix A — Code reference summary

| Question | Answer | Location |
|----------|--------|----------|
| Corpus = O + last 10k? | Yes | `ddap.py:253-264`, `rwr.py:60-74`, `experiment_f.py:505-514` |
| Left-window samples excluded from training? | Yes, when n > W | `rwr.py:61-63` |
| Full history stored? | Yes | `DDAPRegistry.samples`, `rwr.py:3-4` |
| Scratch XGBoost? | Yes | `retraining_engine.py:332-343`, `train_eval.py:250-261` |
| Leakage audit | prediction_id intersection | `ddap.py:267-281` |
| F per-sample predictions | Available | `reports/experiment_f/per_sample_predictions/all_evaluations.parquet` |

---

## Appendix B — Key Experiment F statistics (reference)

| Metric | Value |
|--------|------:|
| Stream rows | 50,241 |
| DDAP evaluations | 97 |
| Promotions | 59 |
| Leakage violations | 0 |
| Candidate recent F1 mean ± std | 0.319 ± 0.176 |
| Evaluations F1 < 0.20 | 26 |
| v1.0 → v1.59 historical F1 | 0.9171 → 0.9037 |
| Full-window evals | 78 |
| Mean holdout FE in old-not-R | 7.6% |

---

*End of Experiment G design document. No implementation has been performed.*
