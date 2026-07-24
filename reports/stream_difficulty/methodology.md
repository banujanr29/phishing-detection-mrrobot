# Stream Difficulty Scoring Methodology

**Method ID:** `if_novelty_plus_xgb_uncertainty_v1`  
**FE contract:** `fe_v2_canonical` / matrix `v2`  
**Generated (UTC):** 2026-07-22T08:42:36.876563+00:00

## Feature-space characteristics (FE v2)

Catalog v2 Approved features (18) mix:

- skewed count / length variables (`url_length`, `num_digits`, …)
- sparse binary keyword flags (`kw_*`)
- a collinear aggregate (`keyword_hit_count`)
- bounded ratios (`digit_ratio`, `alpha_ratio`)

The space is therefore **non-Gaussian**, **heterogeneous**, and **partially discrete**.

## Selected approach

Equal-weight combination of:

1. **Isolation Forest novelty** on standardised FE v2 training features  
   (`novelty_percentile_vs_train` via train ECDF)
2. **XGBoost uncertainty** (`1 - max(p, 1-p)`) from the deployed champion

Composite:

`difficulty_score = novelty_weight * novelty_percentile_vs_train + uncertainty_weight * uncertainty`

## Why not alternatives (summary)

| Approach | Limitation for this project |
|----------|-----------------------------|
| Mahalanobis | Ill-conditioned with binaries/collinearity; Gaussian assumption violated |
| Scaled Euclidean | Ignores correlation; discrete flags distort geometry |
| LOF | Poor scalability on ~850k train; unstable with mixed types |
| Confidence alone | High-confidence errors look “easy”; ignores distributional shift |
| IF alone | Misses model-centric uncertainty on in-support but ambiguous URLs |

## Scope

Scores only. Does **not** assign Easy/Medium/Hard tiers and does **not** alter adaptive learning.
