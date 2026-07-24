# PPAW Sanity Check — First Easy Retrain Only

**Created (UTC):** 2026-07-22T13:43:55.822583+00:00  
**Scope:** single_retrain_sanity_check_easy_first_window  
**Stopped at Easy `row_in_tier`:** 499  
**Elapsed:** 14.4 s

## Verdict

- Implementation behaved correctly: **True**
- Weights reasonable: **True**
- Numerical stability issues: **False**
- Experiment C ready for full run: **True**

- Branch is ppaw_exact as required for n_A=500 with all cells non-empty.
- π̂_w and ρ̂_w match targets within ε=1e-6; mean(w)=1.
- Weight dynamism max/min=366.7 is finite and below κ=10000.

## 1–4. Dataset sizes and class distributions

| Quantity | Value |
|----------|------:|
| Adaptive dataset size | 500 |
| Original dataset size | 850868 |
| Combined training size | 851368 |
| Original n+/n− (rate) | 52119 / 798749 (0.061254) |
| Adaptive n+/n− (rate) | 69 / 431 (0.138000) |

## 5–12. PPAW weights

| Field | Value |
|-------|------:|
| λ (adaptive) | 304.32146 |
| μ (phishing) | 0.82987877 |
| Weighted phishing prior | 0.061254807 |
| Target phishing prior π* | 0.061254807 |
| Weighted adaptive share | 0.15 |
| Target adaptive share ρ* | 0.15 |
| Weight min | 0.71324389 |
| Weight max | 261.55076 |
| Weight mean | 1 |
| max/min ratio | 366.70592 |
| Branch | `ppaw_exact` |

## Mathematical identity checks

| Check | Value | Pass |
|-------|------:|:----:|
| \|π̂_w − π*\| | 0.000e+00 | True |
| \|ρ̂_w − ρ*\| | 2.837e-14 | True |
| mean(w) = 1 | 1.000000000000 | True |

Normalization is a positive global scale; it preserves both weighted moments by construction.

## 13. Candidate validation metrics (PPAW)

| Metric | Value |
|--------|------:|
| Accuracy | 0.99031582 |
| Precision | 0.97292637 |
| Recall | 0.86600153 |
| F1 | 0.91635537 |
| ROC-AUC | 0.974593 |
| PR-AUC | 0.9421075 |

## 14. Promotion decision

- Promoted: **False**
- Rejected: **True**
- Reason: Current model retained
- Current F1: 0.92393591
- Candidate F1: 0.91635537
- Improvement: -0.0075805441

## 15. Δ vs Experiment A (same Easy first retrain, adaptive_n=500)

Experiment A reference: event_id=1, tier=easy, cycle=1, row_in_tier=499.

| Metric | Exp A | PPAW | Δ (PPAW − A) |
|--------|------:|-----:|-------------:|
| Accuracy | 0.99036283 | 0.99031582 | -4.7010596e-05 |
| Precision | 0.97051766 | 0.97292637 | 0.0024087115 |
| Recall | 0.86907137 | 0.86600153 | -0.0030698388 |
| F1 | 0.91699733 | 0.91635537 | -0.00064195984 |
| ROC-AUC | 0.98830994 | 0.974593 | -0.013716944 |
| PR-AUC | N/A | 0.9421075 | N/A |

*Note:* Experiment A comparison payload did not persist PR-AUC

## Conclusion

PPAW-Exact behaved as specified on the first Easy retrain. Identities hold, weights are finite and within the dynamism cap, and the promotion rule still applied unchanged. **Full Experiment C may proceed.**
