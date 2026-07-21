# Domain Shift Validation: Representation vs Residual Lexical Shift

- Generated (UTC): `2026-07-21T16:48:58.653519+00:00`
- Scope: inference-only diagnosis (no retrain, no dataset edits, no adaptive changes).
- Label polarity: PhiUSIIL remapped to project convention via `y = 1 - label_phi`.
- Canonicalization contract: lowercase; strip `http(s)://`; strip leading `www.`; preserve hostname/path/query/fragment.

## Executive verdict

Average feature PSI fell from **0.3479** (raw) to **0.0268** (canonical) — a **92.3%** reduction. Significant-PSI features: 2/18 → 1/18; KS-significant features: 12/18 → 12/18.

Corrected-label inference with the **same frozen** LightGBM bundle on canonicalized PhiUSIIL URLs changes decisions substantially: accuracy 0.4280 → 0.7087; ROC-AUC 0.5229 → 0.8402; pred-phishing rate 0.9999 → 0.1368; FP 134,850 → 0; FN 13 → 68,690; recall 0.9999 → 0.3195.

**A is the primary cause of the raw catastrophic failure; B remains for residual detection quality.** Shared canonicalization removes most feature PSI and eliminates the near-universal phishing/FP flood, but phishing recall and residual hostname-level shift (`domain_length`) show that preprocessing alone does not restore usable phishing detection — adaptive learning remains justified.

## 1. URL format comparison

| Structural trait | Train % | PhiUSIIL % | Abs. gap (pp) |
|------------------|---------:|-----------:|--------------:|
| protocol (http/https) | 6.13 | 100.00 | 93.87 |
| www prefix | 0.27 | 74.90 | 74.63 |
| path | 3.96 | 11.64 | 7.69 |
| query parameters | 1.00 | 2.58 | 1.58 |
| fragments | 0.04 | 0.35 | 0.31 |
| ports | 0.01 | 0.01 | 0.00 |
| subdomains | 14.82 | 94.07 | 79.24 |

Train is dominated by bare-domain identifiers (protocol 6.13%, path 3.96%). PhiUSIIL is dominated by complete URLs (protocol 100.00%, www 74.90%, path 11.64%).

Artefact: `normalization_comparison.csv`.

## 2. Canonicalization experiment (PSI / KS)

| Aggregate | Raw URLs | Canonical URLs | Delta |
|-----------|---------:|---------------:|------:|
| Mean PSI | 0.3479 | 0.0268 | -0.3211 |
| Max PSI | 5.0199 | 0.3216 | -4.6983 |
| Significant PSI count | 2 | 1 | -1 |
| Significant KS count | 12 | 12 | +0 |
| Mean PSI (url_length/num_dots/alpha_ratio/digit_ratio) | 1.2632 | 0.0117 | -1.2515 |

### Per-feature PSI before → after

| Feature | PSI raw | PSI canon | Δ PSI | KS raw | KS canon |
|---------|--------:|----------:|------:|-------:|---------:|
| `alpha_ratio` | 5.0199 | 0.0203 | -4.9996 | 0.7109 | 0.0565 |
| `domain_length` | 1.0949 | 0.3216 | -0.7733 | 0.4567 | 0.2241 |
| `keyword_hit_count` | 0.0322 | 0.0322 | +0.0000 | 0.0206 | 0.0206 |
| `kw_login` | 0.0311 | 0.0311 | +0.0000 | 0.0133 | 0.0133 |
| `digit_ratio` | 0.0233 | 0.0158 | -0.0075 | 0.0681 | 0.0682 |
| `has_at_symbol` | 0.0156 | 0.0155 | -0.0001 | 0.0059 | 0.0059 |
| `num_hyphens` | 0.0097 | 0.0097 | -0.0000 | 0.0778 | 0.0778 |
| `num_dots` | 0.0090 | 0.0101 | +0.0011 | 0.8077 | 0.2020 |
| `kw_account` | 0.0086 | 0.0086 | -0.0000 | 0.0041 | 0.0041 |
| `has_ip_address` | 0.0080 | 0.0080 | +0.0000 | 0.0025 | 0.0025 |
| `kw_update` | 0.0034 | 0.0034 | +0.0000 | 0.0026 | 0.0026 |
| `kw_verify` | 0.0018 | 0.0018 | +0.0000 | 0.0011 | 0.0011 |
| `kw_secure` | 0.0012 | 0.0012 | +0.0000 | 0.0014 | 0.0014 |
| `kw_bank` | 0.0010 | 0.0010 | -0.0000 | 0.0019 | 0.0019 |
| `num_underscores` | 0.0008 | 0.0008 | +0.0000 | 0.0098 | 0.0098 |
| `num_digits` | 0.0005 | 0.0005 | +0.0000 | 0.0885 | 0.0885 |
| `url_length` | 0.0004 | 0.0004 | +0.0000 | 0.8132 | 0.2505 |
| `kw_password` | 0.0002 | 0.0002 | +0.0000 | 0.0001 | 0.0001 |

## 3. Remaining feature shift (canonical, ranked by PSI)

| Rank | Feature | PSI | Level | KS | Significant |
|-----:|---------|----:|-------|---:|:-----------:|
| 1 | `domain_length` | 0.3216 | SIGNIFICANT | 0.2241 | yes |
| 2 | `keyword_hit_count` | 0.0322 | NO_DRIFT | 0.0206 | yes |
| 3 | `kw_login` | 0.0311 | NO_DRIFT | 0.0133 | yes |
| 4 | `alpha_ratio` | 0.0203 | NO_DRIFT | 0.0565 | yes |
| 5 | `digit_ratio` | 0.0158 | NO_DRIFT | 0.0682 | yes |
| 6 | `has_at_symbol` | 0.0155 | NO_DRIFT | 0.0059 | yes |
| 7 | `num_dots` | 0.0101 | NO_DRIFT | 0.2020 | yes |
| 8 | `num_hyphens` | 0.0097 | NO_DRIFT | 0.0778 | yes |
| 9 | `kw_account` | 0.0086 | NO_DRIFT | 0.0041 | yes |
| 10 | `has_ip_address` | 0.0080 | NO_DRIFT | 0.0025 | no |
| 11 | `kw_update` | 0.0034 | NO_DRIFT | 0.0026 | no |
| 12 | `kw_verify` | 0.0018 | NO_DRIFT | 0.0011 | no |
| 13 | `kw_secure` | 0.0012 | NO_DRIFT | 0.0014 | no |
| 14 | `kw_bank` | 0.0010 | NO_DRIFT | 0.0019 | no |
| 15 | `num_underscores` | 0.0008 | NO_DRIFT | 0.0098 | yes |
| 16 | `num_digits` | 0.0005 | NO_DRIFT | 0.0885 | yes |
| 17 | `url_length` | 0.0004 | NO_DRIFT | 0.2505 | yes |
| 18 | `kw_password` | 0.0002 | NO_DRIFT | 0.0001 | no |

Top residual PSI contributors: `domain_length`, `keyword_hit_count`, `kw_login`.

Artefact: `feature_shift_after_normalization.csv`.

## 4. Lexical pattern analysis

| Pattern | Train (raw) | PhiUSIIL (raw) | Train (canon) | PhiUSIIL (canon) |
|---------|------------:|---------------:|--------------:|-----------------:|
| mean hostname length | 14.2107 | 18.4732 | 14.2034 | 18.4359 |
| mean path length | 1.0432 | 3.5955 | 1.0505 | 3.6329 |
| mean subdomain count | 0.1537 | 1.1647 | 0.1504 | 0.4124 |
| mean special-char count | 0.4534 | 2.9865 | 0.3141 | 0.8513 |
| mean digit_ratio feature | 0.0276 | 0.0284 | 0.0286 | 0.0378 |
| mean keyword_hit_count | 0.0073 | 0.0319 | 0.0073 | 0.0319 |
| has_ip_address rate | 0.0001 | 0.0026 | 0.0001 | 0.0026 |
| mean url_length feature | 16.5229 | 35.3670 | 16.0084 | 24.4521 |
| mean domain_length feature | 14.2213 | 21.4689 | 14.2107 | 18.4732 |

Top TLDs (raw):

| Rank | Train TLD | Train count | PhiUSIIL TLD | PhiUSIIL count |
|-----:|-----------|------------:|--------------|---------------:|
| 1 | `com` | 368,305 | `com` | 112,565 |
| 2 | `net` | 39,436 | `org` | 18,793 |
| 3 | `org` | 30,906 | `net` | 7,097 |
| 4 | `ru` | 29,087 | `app` | 6,508 |
| 5 | `de` | 25,897 | `uk` | 6,395 |
| 6 | `uk` | 20,407 | `co` | 5,422 |
| 7 | `br` | 14,054 | `io` | 4,201 |
| 8 | `jp` | 13,249 | `de` | 3,996 |
| 9 | `nl` | 12,145 | `ru` | 3,875 |
| 10 | `in` | 9,698 | `au` | 2,979 |

## 5. False-positive sample (corrected labels, n=200)

Sampling frame: corrected FPs on **raw** PhiUSIIL scoring (n=134,850); random sample without replacement, seed=42.

| Category tag | Count in sample | % |
|--------------|----------------:|--:|
| has_protocol | 200 | 100.0 |
| has_www_prefix | 200 | 100.0 |
| www_homepage_style | 200 | 100.0 |
| news_media | 7 | 3.5 |
| government | 6 | 3.0 |
| educational | 4 | 2.0 |
| ecommerce | 2 | 1.0 |
| corporate | 1 | 0.5 |

Sample mean url_length=27.5; mean path_length=0.0; pct with path=0.0%; pct with query=0.0%; mean confidence=0.999999.

Dominant pattern in the corrected raw-FP sample: complete `https://www.…` legitimate homepage-style URLs (protocol + www, typically no path/query), not path-heavy login/tracking/CDN URLs.

Artefact: `representative_false_positives.csv`.

## 6. Research conclusions (evidence-linked)

1. **Is the remaining degradation mostly URL representation?** **The raw catastrophic mode is mostly A; residual post-normalization degradation is not.** Structural gaps are large (protocol 6.1% vs 100.0%; www 0.3% vs 74.9%; subdomain marker 14.8% vs 94.1%). Canonicalization cut mean PSI by **92.3%** and collapsed pred-phishing rate from **0.9999** to **0.1368**. After normalization, mean PSI is only **0.0268**, but `domain_length` remains SIGNIFICANT (PSI=0.3216) and **12/18** features remain KS-significant. FP sample (§5) is dominated by ordinary `https://www.…` legitimate sites with empty paths — a representation signature — while residual FN mass after canonicalization is a separate failure.

2. **Would simple preprocessing likely solve most of the problem?** **It solves most of the catastrophic FP problem, but not most of the phishing-detection problem.** Canonical scoring raises accuracy **0.4280 → 0.7087** and ROC-AUC **0.5229 → 0.8402**, and eliminates corrected FPs (**134,850 → 0**). However, recall falls to **0.3195** with **68,690** false negatives and F1 **0.4843**. Preprocessing alone therefore does **not** restore a deployable phishing detector.

3. **Do genuine lexical pattern differences remain that justify adaptive learning?** **Yes.** After identical canonicalization: residual PSI is led by `domain_length` (mean hostname length train **14.20** vs PhiUSIIL **18.44**); path length and keyword rates still differ (§4); KS remains significant for **12/18** features; and phishing recall stays **0.3195**.

4. **Would adaptive learning still be valuable if URL normalization improved?** **Yes.** Normalization should be treated as a required preprocessing control, not a substitute for adaptation. Even after shared canonicalization, the frozen champion misses **68.0%** of PhiUSIIL phishing URLs (FN=68,690) while ROC-AUC **0.840** shows ranking signal that an adaptive update could exploit under a polarity-correct stream.

## Bottom line

**Both A and B are evidence-supported, with different roles:** **(A)** URL representation mismatch (bare Tranco domains vs full `https://www.…` PhiUSIIL URLs) is the main driver of the raw near-universal phishing predictions and of **92.3%** of mean feature PSI. **(B)** Residual hostname/path/keyword differences and poor phishing recall after identical canonicalization show that genuine distribution mismatch remains. Therefore: adopt URL normalization as a research control, and still proceed with adaptive learning to address the residual OOD detection gap.
