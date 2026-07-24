# Postmortem Analysis — Hard 10k PPAW Validation

**Status:** Analysis only (no code changes, no new experiments)  
**Date (UTC):** 2026-07-22  
**Artefact under review:** `reports/experiment_c/hard_validation_10k/`  
**Authority:** `docs/Experiment_C_PPAW_Mathematical_Design.md`

This document separates three kinds of claims:

| Tag | Meaning |
|-----|---------|
| **[Evidence]** | Measured in the Hard 10k validation or Experiment A artefacts |
| **[Mathematics]** | Direct consequences of the frozen PPAW equations |
| **[Hypothesis]** | Mechanistic interpretation that is consistent with evidence + maths but not independently proven by a controlled ablation |

---

## 0. What is already settled

**[Evidence]** Implementation correctness is treated as given:

- Unit tests and dual-moment identities passed.
- Easy single-retrain sanity check: branch `ppaw_exact`, \(\hat\pi_w=\pi^\star\), \(\hat\rho_w=\rho^\star\), finite dynamism.
- Hard 10k: **18/18** retrains used `ppaw_exact`; **0** class-only / uniform fallbacks.
- Every logged retrain matched \(\pi^\star\) and \(\rho^\star\); dynamism stayed below \(\kappa=10^4\).

Therefore this postmortem does **not** ask whether PPAW was coded wrong. It asks why, given a correct dual-moment solve, **candidate validation F1 got worse**.

---

## 1. Evidence snapshot

**[Evidence]** Hard first 10k (paired by `row_in_tier` where both experiments retrained):

| Quantity | Experiment A (Hard 10k window) | Hard-only PPAW validation |
|----------|-------------------------------:|--------------------------:|
| Mean candidate F1 | 0.9173 | 0.9039 |
| Mean ΔF1 vs deployed | −0.0066 | −0.0201 |
| Paired mean ΔF1 (PPAW − A) | — | ≈ **−0.0135** |
| Promotions | 0 | 0 |
| Retrains / drift cycles | 18 / 18 | 18 / 18 |

**[Evidence]** Online prediction metrics on the same Hard URLs were **identical**. That is expected: neither run promoted, so both scored with deployed **v1.0**. Degradation is confined to **candidate training quality**, not streaming predictions under a changed deployed model.

**[Evidence]** Adaptive bags in the PPAW Hard-only run were phishing-heavy. Example from the first PPAW retrain (`n_A=1000`): \(n_A^+=752\), \(n_A^-=248\) (75.2% phishing). Later retrains remain in a similar Hard regime.

**[Evidence]** Weight factors over 18 retrains:

- \(\lambda^\star\): mean ≈ 125.7, median ≈ 92.6, range ≈ **52–377**
- \(\mu^\star\): mean ≈ **0.136**, median ≈ 0.130, range ≈ **0.127–0.174**
- \(\hat\pi_w\): always ≈ 0.0612548  
- \(\hat\rho_w\): always ≈ 0.15  

---

## 2. Question 1 — Does preserving π* ≈ 6.1% starve Hard adaptive phishing?

### 2.1 Mathematical structure

**[Mathematics]** PPAW assigns

\[
w_i = \lambda_{g_i}\,\mu_{y_i},
\qquad
\lambda_{\mathcal{O}}=1,\;\mu_{-}=1,
\]

and enforces

\[
\frac{W_{+}}{W}=\pi^\star\approx 0.06125,
\qquad
\frac{W_{\mathcal{A}}}{W}=\rho^\star=0.15.
\]

From (E1),

\[
\mu(\lambda)
=
r^\star\cdot
\frac{n_{\mathcal{O}}^{-} + \lambda n_{\mathcal{A}}^{-}}{n_{\mathcal{O}}^{+} + \lambda n_{\mathcal{A}}^{+}},
\qquad
r^\star=\frac{\pi^\star}{1-\pi^\star}\approx 0.06525.
\]

On a phishing-heavy Hard adaptive bag, \(n_A^+ \gg n_A^-\). Raising \(\lambda\) (to hit \(\rho^\star\)) increases the weighted phishing mass in the numerator of the prior unless \(\mu\) shrinks. The solve therefore **systematically pushes \(\mu^\star\) below 1**.

### 2.2 Effective influence of adaptive phishing

**[Mathematics]** Per-row factors (gauge form, before mean-1 normalization; ratios are invariant):

| Cell | Factor |
|------|--------|
| Original legitimate | \(1\) |
| Original phishing | \(\mu\) |
| Adaptive legitimate | \(\lambda\) |
| Adaptive phishing | \(\lambda\mu\) |

**[Evidence + Mathematics]** At the first Hard retrain (\(\lambda\approx 376.56\), \(\mu\approx 0.1736\)):

| Cell | Relative factor vs orig. legitimate |
|------|------------------------------------:|
| Original legitimate | 1 |
| Original phishing | ≈ 0.174 |
| Adaptive legitimate | ≈ 377 |
| Adaptive phishing | ≈ **65.4** (\(\lambda\mu\)) |

So adaptive phishing is **not** globally “ignored”: \(\lambda\mu \gg 1\) relative to original legitimate.  
But relative to **adaptive legitimate**, adaptive phishing is downweighted by exactly \(\mu\):

\[
\frac{w(A,+)}{w(A,-)} = \mu \approx 0.13\text{–}0.17.
\]

**[Hypothesis]** On Hard traffic, most adaptive rows are phishing. Prior preservation therefore forces the **majority of the adaptive bag** to sit under the small class factor \(\mu\). The group boost \(\lambda\) lifts the adaptive block as a whole, but the class factor **preferentially amplifies the scarce adaptive legitimate rows** and **suppresses the abundant adaptive phishing rows** inside that block. That is the opposite of “learn the Hard phishing patterns harder.”

**Answer to Q1:**  
**Partially yes, but the mechanism is more precise than “too little influence overall.”**  
Adaptive phishing still receives large absolute weight via \(\lambda\mu\). What prior preservation *does* do is force \(\mu\ll 1\), which **relative to other adaptive rows** and **relative to a naive Hard upweight**, under-emphasizes Hard phishing labels. That is a direct consequence of insisting \(\pi_w=\pi_{\mathrm{val}}\) while \(\widehat{\pi}_A\) is Hard-like.

---

## 3. Question 2 — Interpreting \(\mu\approx 0.136\)

**[Mathematics]** \(\mu^\star=\mu_{+}\) is the phishing multiplier with \(\mu_{-}=1\). Mean \(\mu\approx 0.136\) means every phishing row (original *and* adaptive) is weighted at roughly **13.6%** of a legitimate row *within the same group*.

**[Mathematics]** This is **expected** whenever:

1. \(\pi^\star\) is small (~6%), and  
2. the adaptive bag (and/or the λ-boosted adaptive mass) is phishing-heavy,

because (E1) must pull \(W_+/W\) back down to \(\pi^\star\). Empirically \(\mu\) stayed in a tight band (~0.127–0.174) across all 18 Hard retrains — consistent with a stable Hard prior mismatch, not solver noise.

**[Hypothesis]** Could this suppress learning? Yes, in two coupled ways:

1. **Within-group:** Hard phishing patterns compete against upweighted Hard legitimate patterns at ratio \(\mu:1\).  
2. **Global phishing mass:** Original phishing is also scaled by \(\mu\), so the rare-class signal from the champion’s original support is weakened at the same time adaptive phishing is partially suppressed.

**[Evidence]** Candidate F1 fell while identities held — consistent with “correct prior repair that is hostile to Hard phishing learning,” not with “broken weights.”

---

## 4. Question 3 — Interpreting \(\lambda\), and the four effective weights

### 4.1 Why \(\lambda\) is large and falls as \(n_A\) grows

**[Mathematics]** Constraint (C2) requires adaptive rows to carry 15% of total weight against ~851k originals. Early on, \(n_A\) is small ⇒ \(\lambda^\star\) must be large. As \(n_A\) grows from 1k→9.5k, less per-row boost is needed ⇒ \(\lambda^\star\) falls (**[Evidence]**: 377 → ~52).

### 4.2 Why \(\mu\) moves with \(\lambda\)

**[Mathematics]** From (E1), larger \(\lambda\) with \(n_A^+/n_A^-\) high increases phishing pressure ⇒ \(\mu(\lambda)\) must fall to keep \(\pi^\star\). Empirically both move together: early high-\(\lambda\) / higher-\(\mu\) end of the band, later lower-\(\lambda\) / lower-\(\mu\) (**[Evidence]** \(\mu\) max at first retrain, near min later).

### 4.3 Combined effective weights (conceptual)

**[Mathematics]** Using gauge factors (ratios preserved after normalization):

| Cell | Symbol | Early Hard retrain (≈) | Late Hard retrain (≈) |
|------|--------|------------------------:|----------------------:|
| Original legitimate | \(1\) | 1 | 1 |
| Original phishing | \(\mu\) | 0.174 | 0.127 |
| Adaptive legitimate | \(\lambda\) | 377 | 52 |
| Adaptive phishing | \(\lambda\mu\) | 65 | 6.6 |

**[Hypothesis]** The “adaptive learning” channel that survives prior repair is disproportionately **adaptive legitimate** (\(\lambda\)), not adaptive phishing (\(\lambda\mu\)). On Hard streams that is a structural mismatch: the information the stream is trying to inject is mostly phishing geometry, but the objective pays more per-row for the minority legitimate Hard examples.

---

## 5. Question 4 — Does \(\rho^\star=0.15\) cap learning once adaptive data is informative?

**[Mathematics]** \(\rho^\star\) caps the **total adaptive weight share**, not the information content. Even if Hard adaptive rows become highly informative, their aggregate contribution to the empirical risk cannot exceed 15% of \(W\).

**[Evidence]** By the end of the 10k run, row share is \(n_A/(n_O+n_A)\approx 10\mathrm{k}/860\mathrm{k}\approx 1.2\%\), while weight share is fixed at 15% — so PPAW still *upweights* adaptive rows relative to uniform. The cap is not “no adaptive influence”; it is “no more than 15%.”

**[Hypothesis]** For Hard-only phishing floods, 15% may be:

- enough to move the learner (candidate F1 clearly changed vs Exp A), yet  
- still dominated by original mass (85%), and  
- internally misallocated by \(\mu\ll 1\) toward adaptive legitimate.

So \(\rho^\star=0.15\) can limit how far Hard adaptation can go, but it is **unlikely to be the sole** cause of the −0.013 paired F1 gap; the \(\mu\)-suppression mechanism is at least as central.

---

## 6. Question 5 — Cause A (PPAW assumptions) vs B (Hard-only protocol)?

### 6.1 What each explanation predicts

| Explanation | Prediction |
|-------------|------------|
| **A. PPAW dual-moment assumptions** | On phishing-heavy adaptive bags, \(\mu\ll 1\) suppresses adaptive phishing relative to adaptive legitimate; candidates underperform on validation F1 even when identities hold. |
| **B. Hard-only protocol** | Starting adaptive history empty on Hard creates a harsher corpus than Exp A’s Easy→Medium→Hard accumulation; comparison to Exp A Hard 10k overstates harm. |

### 6.2 Discrimination using available evidence

**[Evidence]** Identities held and branch was always `ppaw_exact` ⇒ degradation is not a failed solve.

**[Evidence]** Paired candidate F1 is worse at matched Hard `row_in_tier` ⇒ something about *this* training objective/corpus differs from Exp A’s unweighted progressive objective.

**[Evidence]** Exp A Hard window had adaptive sizes ≈ 158k–167k with Easy/Medium history; PPAW validation had adaptive sizes 1k–10k, Hard-only (**protocol mismatch**).

**[Mathematics]** The \(\mu\ll 1\) mechanism activates precisely when adaptive phishing prevalence is high — which Hard-only maximizes from the first retrain.

**[Hypothesis — synthesis]**  
The degradation is **primarily an interaction**:

1. **PPAW’s prior constraint (A)** is hostile to Hard phishing-majority bags via small \(\mu\);  
2. **Hard-only cold start (B)** maximizes that hostility immediately and denies the Easy/Medium “soft landing” Exp A had.

It is **not** “B alone with a benign weighting,” nor “A alone with a matched progressive protocol.” Given only this validation, we cannot fully separate A from B without a progressive PPAW run. But the equations show A is **active and directionally harmful** under Hard composition; B makes the test **pessimistic** for judging full Experiment C.

**Best short answer:** **Both, with A providing the mechanism and B amplifying exposure.** If forced to choose one label for “why candidates worsened *in this file*,” prefer **A operating under a B-stressed regime**.

---

## 7. Question 6 — Is Hard-only 10k representative, pessimistic, or invalid?

| Label | Fit |
|-------|-----|
| **Invalid** | **No.** Same FE, model, drift, promotion, cadence, membership; PPAW identities held. It is a valid stress test of Hard + PPAW. |
| **Representative of full Exp C** | **No.** Full Exp C is Easy→Medium→Hard with cumulative adaptive state; Exp A Hard 10k is not a matched control for Hard-only PPAW. |
| **Pessimistic for full Exp C** | **Yes (best label).** |

**[Logical support for “pessimistic”]**

1. Hard-only forces high \(\widehat{\pi}_A\) before any milder adaptive mass exists → maximizes \(\mu\)-suppression early.  
2. Exp A’s Hard candidates benefited from a large mixed adaptive bag (Easy/Medium dilution of Hard prior) under **unweighted** training — a different objective *and* a different corpus.  
3. Online metrics equality shows the deployed model path was unchanged; the validation stresses **candidate fitting**, especially early Hard-only fits with extreme \(\lambda\).  
4. Therefore a negative Hard-only result **can reject “PPAW helps immediately on Hard cold-start”**, but **cannot cleanly reject** “PPAW helps (or is neutral) on the official progressive schedule.”

---

## 8. Question 7 — Should official Experiment C still run?

### 8.1 Hypothesis under test in Experiment C

Official Experiment C asks whether **PPAW-Exact on the progressive Easy→Medium→Hard protocol** improves promotion / candidate ΔF1 relative to Experiment A’s unweighted progressive baseline.

### 8.2 What Hard 10k can and cannot decide

| Claim | Status after Hard 10k |
|-------|------------------------|
| PPAW implementation is correct | Supported |
| PPAW always improves candidates | **Falsified for Hard-only cold-start** |
| PPAW fails on official progressive Exp C | **Not established** |
| PPAW is worth a progressive test | Still open |

### 8.3 Recommendation

**[Hypothesis / decision]** **Official Experiment C should still be executed**, with the Hard 10k result treated as:

- a **correctness + stress** result, and  
- a **prior warning** that Hard-majority adaptive bags activate a \(\mu\)-suppression regime,

**not** as a sufficient rejection of the progressive Experiment C hypothesis.

Reasons:

1. The matched control for Exp C is progressive Exp A, not Hard-only vs progressive Exp A.  
2. Easy/Medium phases may keep \(\widehat{\pi}_A\) lower for longer, producing milder \(\mu\) trajectories than Hard cold-start.  
3. Rejecting Exp C now would conflate a pessimistic protocol with the official factor.  
4. The cost of one progressive run is justified because the scientific question remains unanswered; the Hard result **updates expectations downward** but does not close the question.

If Exp C is run, the Hard 10k postmortem predicts: watch \(\mu^\star(t)\) and Hard-tier paired ΔF1; if \(\mu\) remains ≪ 1 and candidate F1 stays below Exp A through Hard, *then* the dual-moment hypothesis itself is in serious trouble under the official protocol.

---

## 9. Summary table

| # | Question | Concise answer |
|---|----------|----------------|
| 1 | Does π* preservation starve Hard phishing? | **Relative yes** via \(\mu\ll 1\) inside the adaptive bag; absolute adaptive phishing weight can still be \(\lambda\mu\gg 1\). |
| 2 | Is \(\mu\approx 0.136\) expected / suppressing? | **Expected** under Hard prior mismatch; **plausibly suppressing** phishing learning. |
| 3 | λ↑ while μ↓; four weights? | λ fights dilution; μ repairs prior; cells: \(1,\mu,\lambda,\lambda\mu\). |
| 4 | Does ρ*=0.15 limit learning? | **Caps** adaptive mass at 15%; contributes but is not the whole story. |
| 5 | A vs B? | **Interaction; A=mechanism, B=amplifier/pessimism.** |
| 6 | Representative / pessimistic / invalid? | **Pessimistic** (valid stress, not representative of full Exp C). |
| 7 | Still run official Exp C? | **Yes** — Hard 10k does not suffice to reject the progressive hypothesis. |

---

## 10. Explicit non-claims

This analysis does **not**:

- propose code changes or new weight formulas;
- claim Exp C will succeed;
- treat Hard-only ΔF1 as an unbiased estimator of progressive Exp C ΔF1;
- reopen implementation-correctness questions already closed by tests and identity checks.

---

*End of postmortem.*
