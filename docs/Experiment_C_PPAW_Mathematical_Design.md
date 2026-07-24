# Experiment C — PPAW Mathematical Design & Implementation Specification

**Status:** Design only — **no code**  
**Date (UTC):** 2026-07-22  
**Strategy:** Prior-Preserving Adaptive Weighting (PPAW)  
**Authority:** `docs/Experiment_C_Root_Cause_Recommendation.md`

---

## 0. Non-negotiable constraints

| Item | Requirement |
|------|-------------|
| FE v2 | Unchanged |
| XGBoost family & champion hyperparameters | Unchanged |
| Promotion rule | `candidate_f1 > current_f1` unchanged |
| Drift detection | Unchanged |
| Corpus **membership** | Every original training row **and** every verified adaptive row is retained |

PPAW changes **only** the per-row `sample_weight` vector passed into the existing XGBoost `fit`. It does not drop, synthesize, or duplicate rows.

---

## 1. Notation

| Symbol | Meaning |
|--------|---------|
| \(\mathcal{O}\) | Original training set |
| \(\mathcal{A}\) | Full verified adaptive set at a retrain attempt |
| \(\mathcal{D} = \mathcal{O} \cup \mathcal{A}\) | Training membership (unchanged) |
| \(n_{\mathcal{O}}, n_{\mathcal{A}}, n\) | \(|\mathcal{O}|\), \(|\mathcal{A}|\), \(n_{\mathcal{O}}+n_{\mathcal{A}}\) |
| \(n_{g}^{+}, n_{g}^{-}\) | Phishing / legitimate counts in group \(g \in \{\mathcal{O},\mathcal{A}\}\) |
| \(y_i \in \{0,1\}\) | Label of row \(i\) (1 = phishing) |
| \(g_i \in \{\mathcal{O},\mathcal{A}\}\) | Group of row \(i\) |
| \(w_i > 0\) | Sample weight for row \(i\) |
| \(\pi^\star\) | Target **effective** phishing prior |
| \(\rho^\star\) | Target **adaptive weight share** (anti-dilution) |
| \(r^\star = \pi^\star / (1-\pi^\star)\) | Target phishing odds |

**Pre-registered constants for Experiment C**

\[
\pi^\star \;=\; \widehat{\pi}_{\mathrm{val}}
\;=\;
\frac{1}{|\mathcal{V}|}\sum_{(x,y)\in\mathcal{V}} \mathbf{1}[y=1]
\;\approx\; 0.0612548
\]

(use the **exact** empirical validation phishing rate at experiment freeze time, not a rounded 6.13% in code).

\[
\rho^\star \;=\; 0.15
\]

**Justification for \(\rho^\star=0.15\):** In Experiment A, adaptive row share never exceeded ≈ 0.22 even at full stream end, and early retrains had share ≪ 0.01. Setting \(\rho^\star=0.15\) forces a meaningful adaptive mass (anti-dilution) without letting adaptive dominate the objective. \(\rho^\star\) is an Experiment C factor and must be frozen before the run.

Scale of \(w\) is irrelevant to XGBoost up to a constant; we normalize at the end (Section 5).

---

## 2. Design choice: combination of group and class weights

### 2.1 Decision

Use a **bilinear (factored) weight**

\[
\boxed{
w_i \;=\; \lambda_{g_i}\,\mu_{y_i}
}
\]

i.e. a **combination of**

1. **Group weights** \(\lambda_{\mathcal{O}}, \lambda_{\mathcal{A}}\) — control adaptive vs original influence (anti-dilution), and  
2. **Class weights** \(\mu_{+}, \mu_{-}\) — control effective phishing prior (prior preservation).

### 2.2 Why not a single factor alone?

| Scheme | Hits \(\pi^\star\)? | Hits \(\rho^\star\)? | Verdict |
|--------|---------------------|---------------------|---------|
| Class weights only | Yes | No (adaptive share stays ≈ \(n_{\mathcal{A}}/n\)) | Fails anti-dilution early |
| Group weights only | No (adaptive bag is phishing-heavy) | Yes | Fails prior preservation — Exp A failure mode |
| **Group × class** | **Yes** | **Yes** (with solve below) | **Required** |

Experiment A showed ΔF1 is strongly tied to **adaptive phishing prevalence** (corr ≈ −0.65). Group-only upweighting would **increase** effective phishing rate. Class-only weighting would leave early adaptive mass negligible against 850k originals. Hence both factors are necessary.

---

## 3. Exact constraints

Let cell totals (weighted counts)

\[
W_{g,y} \;=\; \lambda_g\,\mu_y\,n_{g}^{y}
\quad\text{with}\quad
n_{g}^{1}=n_{g}^{+},\; n_{g}^{0}=n_{g}^{-}.
\]

\[
W_{+}=\sum_{g} W_{g,+},\qquad
W_{-}=\sum_{g} W_{g,-},\qquad
W=W_{+}+W_{-},
\]

\[
W_{\mathcal{A}}=\sum_{y} W_{\mathcal{A},y}.
\]

**Constraint A — prior preservation**

\[
\frac{W_{+}}{W} \;=\; \pi^\star
\quad\Leftrightarrow\quad
\frac{W_{+}}{W_{-}} \;=\; r^\star.
\tag{C1}
\]

**Constraint B — anti-dilution**

\[
\frac{W_{\mathcal{A}}}{W} \;=\; \rho^\star.
\tag{C2}
\]

**Gauge fixing (scale invariance)**

\[
\lambda_{\mathcal{O}} \;=\; 1,\qquad \mu_{-} \;=\; 1.
\tag{C3}
\]

Unknowns: \(\lambda_{\mathcal{A}}=\lambda>0\) and \(\mu_{+}=\mu>0\).

---

## 4. Closed-form / numeric solution for \((\lambda,\mu)\)

### 4.1 Prior equation → \(\mu\) as a function of \(\lambda\)

From (C1) and (C3):

\[
\mu\,(\,n_{\mathcal{O}}^{+} + \lambda\,n_{\mathcal{A}}^{+}\,)
\;=\;
r^\star\,(\,n_{\mathcal{O}}^{-} + \lambda\,n_{\mathcal{A}}^{-}\,)
\]

\[
\boxed{
\mu(\lambda)
\;=\;
r^\star\cdot
\frac{n_{\mathcal{O}}^{-} + \lambda\,n_{\mathcal{A}}^{-}}{n_{\mathcal{O}}^{+} + \lambda\,n_{\mathcal{A}}^{+}}
}
\tag{E1}
\]

### 4.2 Dilution equation → solve for \(\lambda\)

With \(\mu=\mu(\lambda)\):

\[
W_{\mathcal{A}}(\lambda)=\lambda\bigl(\mu(\lambda)\,n_{\mathcal{A}}^{+} + n_{\mathcal{A}}^{-}\bigr),
\quad
W_{\mathcal{O}}(\lambda)=\mu(\lambda)\,n_{\mathcal{O}}^{+} + n_{\mathcal{O}}^{-}.
\]

(C2) becomes

\[
W_{\mathcal{A}}(\lambda)\,(1-\rho^\star)
\;=\;
\rho^\star\,W_{\mathcal{O}}(\lambda).
\tag{E2}
\]

Substitute (E1) into (E2). The result is a **scalar equation in \(\lambda\)** (rational). Under the Experiment A regime (\(n_{\mathcal{O}}\gg n_{\mathcal{A}}\), \(n_{g}^{\pm}>0\)), there is a unique \(\lambda^\star>0\) satisfying (E2).

**Implementation requirement (when coded later):** solve (E2) by safeguarded scalar search (e.g. Brent) on \(\lambda\in(0,\lambda_{\max}]\) with

\[
\lambda_{\max}
\;=\;
\max\!\left(
\frac{\rho^\star}{1-\rho^\star}\cdot\frac{n_{\mathcal{O}}}{n_{\mathcal{A}}},
\;
10^3
\right).
\]

Then set \(\mu^\star=\mu(\lambda^\star)\) from (E1).

### 4.3 Final per-row weights

\[
\boxed{
\begin{aligned}
\lambda_{\mathcal{O}}&=1,
&
\lambda_{\mathcal{A}}&=\lambda^\star,
&
\mu_{-}&=1,
&
\mu_{+}&=\mu^\star,\\[4pt]
w_i
&=
\lambda_{g_i}\,\mu_{y_i}
=
\begin{cases}
\mu^\star & i\in\mathcal{O},\; y_i=1\\
1 & i\in\mathcal{O},\; y_i=0\\
\lambda^\star\mu^\star & i\in\mathcal{A},\; y_i=1\\
\lambda^\star & i\in\mathcal{A},\; y_i=0
\end{cases}
\end{aligned}
}
\tag{E3}
\]

### 4.4 Normalization (numerical stability for XGBoost)

\[
\boxed{
\tilde{w}_i \;=\; \frac{w_i}{\frac{1}{n}\sum_{j\in\mathcal{D}} w_j}
}
\tag{E4}
\]

so \(\mathrm{mean}(\tilde{w})=1\). Pass \(\tilde{w}\) as `sample_weight`. Normalization preserves \(\pi^\star\) and \(\rho^\star\).

### 4.5 Exact identities after solving

By construction:

\[
\frac{\sum_i \tilde{w}_i\mathbf{1}[y_i=1]}{\sum_i \tilde{w}_i}
\;=\;\pi^\star,
\qquad
\frac{\sum_{i\in\mathcal{A}}\tilde{w}_i}{\sum_i \tilde{w}_i}
\;=\;\rho^\star.
\]

---

## 5. How adaptive samples gain influence without breaking the prior

Adaptive influence is injected **only through \(\lambda^\star>1\)** (typically), which increases \(W_{\mathcal{A}}/W\) to \(\rho^\star\).

Prior preservation is restored **by \(\mu^\star\)**, which rescales phishing vs legitimate **globally** (both groups) so that the **weighted** phishing rate remains \(\pi^\star\).

Intuition:

- \(\lambda\) says: “pay more attention to adaptive *rows*.”  
- \(\mu\) says: “but do not let the phishing-heavy adaptive bag pull the training prior away from validation.”  

Because weights factor, adaptive phishing and adaptive legitimate are both boosted by \(\lambda\), then phishing (in **both** groups) is adjusted by \(\mu\). The net effect is: adaptive **feature patterns** matter more, while the **label prior** stays validation-aligned.

---

## 6. Degenerate / early-cycle safeguards (specification)

If any of the following hold, **do not** use the full PPAW solve; use the fallback in 6.2:

1. \(n_{\mathcal{A}} < n_{\mathcal{A}}^{\min}\) with pre-registered \(n_{\mathcal{A}}^{\min}=500\) (one full window).  
2. Any cell empty: \(n_{g}^{y}=0\) for some \(g,y\).  
3. Solver fails to find \(\lambda^\star>0\) with \(|W_{\mathcal{A}}/W-\rho^\star|<\varepsilon\) (\(\varepsilon=10^{-6}\)).  
4. Weight dynamism too extreme: \(\max_i w_i / \min_i w_i > \kappa\) with \(\kappa=10^{4}\) before normalization.

### 6.2 Fallback hierarchy

1. **Class-only prior repair** (still membership-complete):  
   \(\lambda_{\mathcal{O}}=\lambda_{\mathcal{A}}=1\), \(\mu_{-}=1\),  
   \(\mu_{+}=r^\star(n_{\mathcal{O}}^{-}+n_{\mathcal{A}}^{-})/(n_{\mathcal{O}}^{+}+n_{\mathcal{A}}^{+})\), then (E4).  
   Hits \(\pi^\star\); does **not** enforce \(\rho^\star\).  
2. If class-only also impossible (no positive labels): uniform \(w_i=1\).

Log which branch was used on every retrain attempt.

---

## 7. Comparison to rejected alternatives

| Alternative | Why inferior for Experiment C |
|-------------|-------------------------------|
| **Adaptive-only upweighting** (\(\lambda_{\mathcal{A}}\uparrow\), no \(\mu\)) | Increases effective phishing prior further; Exp A shows ΔF1 **worsens** as adaptive prevalence rises (corr ≈ −0.65). Attacks dilution but amplifies the dominant failure mode. |
| **Original downsampling** | Changes effective membership / coverage; high variance; discards original support the champion was built on; not needed if weights can express the same trade-off. |
| **`class_weight` only** (sklearn-style balanced) | Typically targets balanced classes (\(\pi=0.5\)) or inverse-frequency priors — **not** \(\pi^\star\approx 0.061\). Also ignores adaptive/original dilution. |
| **Random oversampling** | Alters multiplicity (not pure weighting); variance; duplicates; can inflate adaptive phishing mass without exact prior control; membership “with replacement” differs from the frozen membership semantics. |
| **SMOTE** | Synthesizes features → **violates FE v2 frozen real-URL feature semantics**; inappropriate for this research constraint set. |

PPAW is preferable because it is the minimal intervention that **exactly** enforces the two Experiment-A-motivated moments \((\pi^\star,\rho^\star)\) without changing features, labels, membership, model, or promotion.

---

## 8. Risks and mitigations

| Risk | Mechanism | Mitigation |
|------|-----------|------------|
| **Overfitting to adaptive bag** | Large \(\lambda^\star\) concentrates loss on recent stream regimes | Cap \(\rho^\star=0.15\); keep full original support; promotion still requires validation F1 win |
| **Unstable weights early** | Small \(n_{\mathcal{A}}\) ⇒ large \(\lambda\) | \(n_{\mathcal{A}}^{\min}\) fallback; dynamism cap \(\kappa\) |
| **Probability calibration shift** | Reweighted ERM moves logits vs original champion | Do not change promotion metric (F1@0.5 as frozen); optionally *report* ECE/Brier as diagnostics only — no threshold retune in C |
| **Cell extremals** | Hard-tier phishing flood ⇒ \(\mu^\star\) may shrink | Expected; prior constraint is intentional; monitor \(\mu^\star,\lambda^\star\) time series |
| **Leakage** | Using test prior instead of validation | \(\pi^\star\) **must** be validation empirical rate (promotion-aligned) |
| **False sense of “more data”** | Weights ≠ new information | Disclose that C tests **reweighting**, not new labels |

---

## 9. Worked structural example (symbolic)

At a retrain with counts \(n_{\mathcal{O}}^{\pm}, n_{\mathcal{A}}^{\pm}\):

1. Compute \(r^\star=\pi^\star/(1-\pi^\star)\).  
2. Find \(\lambda^\star\) solving (E2) with \(\mu(\lambda)\) from (E1).  
3. Set \(\mu^\star=\mu(\lambda^\star)\).  
4. Assign \(w_i\) by (E3); normalize by (E4).  
5. Fit XGBoost with existing champion hyperparameters on features/labels of \(\mathcal{D}\) with `sample_weight=\tilde{w}`.  
6. Evaluate candidate on validation; apply frozen rule \(F1_{\mathrm{cand}}>F1_{\mathrm{deployed}}\).

No row is removed. No synthetic URL features are created.

---

## 10. Logging specification (for later implementation)

Every retrain attempt must record:

- \(n_{\mathcal{O}}^{+},n_{\mathcal{O}}^{-},n_{\mathcal{A}}^{+},n_{\mathcal{A}}^{-}\)
- \(\pi^\star,\rho^\star\)
- \(\lambda^\star,\mu^\star\)
- realized \(\hat\pi_w,\hat\rho_w\) after normalization (should match targets within \(\varepsilon\))
- weight dynamism \(\max\tilde{w}/\min\tilde{w}\)
- branch: `ppaw_exact` | `ppaw_class_only` | `uniform`
- candidate validation metrics and promotion decision (unchanged schema + these fields)

---

## 11. Final formulation to implement for Experiment C

### **PPAW-Exact (Group × Class, dual-moment)**

\[
\tilde{w}_i
\;=\;
\mathrm{normalize}
\bigl(
\lambda_{g_i}\,\mu_{y_i}
\bigr)
\]

with \(\lambda_{\mathcal{O}}=1\), \(\mu_{-}=1\), and \((\lambda_{\mathcal{A}},\mu_{+})=(\lambda^\star,\mu^\star)\) the unique positive solution of

\[
\mu
\;=\;
r^\star
\frac{n_{\mathcal{O}}^{-}+\lambda n_{\mathcal{A}}^{-}}{n_{\mathcal{O}}^{+}+\lambda n_{\mathcal{A}}^{+}},
\qquad
\frac{\lambda(\mu n_{\mathcal{A}}^{+}+n_{\mathcal{A}}^{-})}
{\lambda(\mu n_{\mathcal{A}}^{+}+n_{\mathcal{A}}^{-})+(\mu n_{\mathcal{O}}^{+}+n_{\mathcal{O}}^{-})}
\;=\;
\rho^\star,
\]

using

\[
\pi^\star=\widehat{\pi}_{\mathrm{val}}\approx 0.0612548,
\qquad
\rho^\star=0.15,
\]

and the safeguards in Section 6.

**This is the single weighting formulation recommended for Experiment C.**

---

## 12. Out of scope

- Code, API changes, or Experiment C execution  
- Changing MAGG, drift, promotion, FE, or XGBoost hyperparameters  
- SMOTE / feature synthesis / row dropping
