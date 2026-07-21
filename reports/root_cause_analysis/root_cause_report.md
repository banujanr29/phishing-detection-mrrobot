# Root Cause Analysis: PhiUSIIL Generalisation Failure

- Generated (UTC): `2026-07-21T16:35:22.859966+00:00`
- Scope: inference-time diagnosis only (no retrain, no dataset edits, no adaptive changes).
- Model: deployed LightGBM `ModelBundle` (`models/tuned/LightGBM/model_bundle.joblib`).
- Feature pipeline: Catalog v2 `extract_features_batch` / `APPROVED_MODEL_FEATURES`.

## Executive verdict

**Primary cause of the published baseline metrics: label polarity mismatch (implementation / evaluation contract error), not feature-engineering bugs.**

UCI documents PhiUSIIL as `label 1 = legitimate`, `label 0 = phishing`. This project's training contract is the opposite: `1 = phishing`, `0 = legitimate`. The baseline evaluation treated PhiUSIIL labels under the training convention without remapping, which invertedly scores true legitimate rows as the positive class.

**Secondary, independent finding: even after correcting PhiUSIIL polarity, the model still predicts nearly every URL as phishing with very high confidence.** That behaviour is supported by large feature distribution shift (PSI/KS) and training corpus bias (short Tranco domains vs longer full-URL PhiUSIIL strings).

Overall classification: **dataset label incompatibility (evaluation) + genuine domain shift / training-distribution bias (model behaviour)**.

## 1. Label consistency

### Training / project convention

| Label | Meaning | Evidence |
|------:|---------|----------|
| 0 | Legitimate / benign | `docs/research/master_dataset.md`; Tranco rows |
| 1 | Phishing | `docs/research/master_dataset.md`; PhishTank rows |

- Train class rate (`label==1` phishing): **0.0613** (n=850,868).

### PhiUSIIL official convention (UCI)

| Label | Meaning (UCI) | Count in local CSV |
|------:|---------------|-------------------:|
| 0 | Phishing | 100,945 |
| 1 | Legitimate | 134,850 |

Authoritative source: [UCI PhiUSIIL dataset page](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) — *"Label 1 corresponds to a legitimate URL, label 0 to a phishing URL."*

Qualitative URL check (local CSV):

- Raw `label=1` examples include university / organisation sites (e.g. `uni-mainz.de`, `aap.org`).
- Raw `label=0` examples include brand-lookalike / free-hosting phishing patterns (e.g. `paypal-…`, `firebaseapp.com` credential paths).

**Mismatch confirmed:** project positive class ≠ PhiUSIIL positive class. Correct remapping for project metrics is `y_project = 1 - label_phiusiil` (phishing rate under project convention = **0.4281**).

## 2. Feature engineering verification

| Check | Result |
|-------|--------|
| `feature_names_match_bundle` | True |
| `feature_order` | url_length → num_dots → num_digits → num_hyphens → num_underscores → has_at_symbol → has_ip_address → domain_length → kw_login → kw_verify → kw_secure → kw_account → kw_update → kw_bank → kw_password → keyword_hit_count → digit_ratio → alpha_ratio |
| `n_features` | 18 |
| `train_nan_count` | 0 |
| `phi_nan_count` | 0 |
| `train_dtypes_all_float` | True |
| `phi_dtypes_all_float` | True |
| `champion_scaler` | none/absent |
| `same_extractor` | src.feature_engineering.extract_features_batch (Catalog v2) |

Conclusion: **no evidence of feature-name, feature-order, scaling, NaN, or dtype mismatch** between the deployed Catalog v2 path and the PhiUSIIL scoring path used here.

## 3. Feature distribution comparison

Reference = `datasets/ml/train.csv` Catalog features used for champion training. Current = Catalog v2 re-extraction on PhiUSIIL URLs.

### Highest PSI features

| Feature | PSI | Level |
|---------|----:|-------|
| `alpha_ratio` | 5.0199 | SIGNIFICANT |
| `domain_length` | 1.0949 | SIGNIFICANT |
| `keyword_hit_count` | 0.0322 | NO_DRIFT |
| `kw_login` | 0.0311 | NO_DRIFT |
| `digit_ratio` | 0.0233 | NO_DRIFT |
| `has_at_symbol` | 0.0156 | NO_DRIFT |
| `num_hyphens` | 0.0097 | NO_DRIFT |
| `num_dots` | 0.0090 | NO_DRIFT |

### Highest KS features

| Feature | KS | p-value | Significant |
|---------|---:|--------:|:-----------:|
| `url_length` | 0.8132 | 0.000e+00 | yes |
| `num_dots` | 0.8077 | 0.000e+00 | yes |
| `alpha_ratio` | 0.7109 | 0.000e+00 | yes |
| `domain_length` | 0.4567 | 0.000e+00 | yes |
| `num_digits` | 0.0885 | 0.000e+00 | yes |
| `num_hyphens` | 0.0778 | 0.000e+00 | yes |
| `digit_ratio` | 0.0681 | 0.000e+00 | yes |
| `keyword_hit_count` | 0.0206 | 1.822e-68 | yes |

Figures: `figures/feature_histograms.png`, `figures/feature_boxplots.png`. Tables: `feature_distribution_comparison.csv`, `psi_results.csv`, `ks_results.csv`.

Aggregate: average PSI = **0.3479**, max PSI = **5.0199**, significant KS features = **12/18**.

## 4. Prediction behaviour

### Metrics under naive (incorrect) PhiUSIIL polarity

This matches the published baseline (treating Phi `label` as if `1=phishing`).

| Metric | Value |
|--------|------:|
| accuracy | 0.5719502109883585 |
| precision | 0.5719266101738046 |
| recall | 1.0 |
| f1 | 0.7276759696950075 |
| roc_auc | 0.47711708529406377 |
| tp | 134850 |
| fp | 100932 |
| tn | 13 |
| fn | 0 |
| pred_positive_rate | 0.9999448673635998 |

Interpretation under UCI polarity: the **100,932 naive false positives** are almost entirely **true phishing URLs** (Phi `label=0`) that the model correctly scores as phishing under the project convention. The **134,850 naive true positives** are almost entirely **true legitimate URLs** (Phi `label=1`) that the model incorrectly scores as phishing.

### Metrics after polarity correction (`y = 1 - label_phi`)

| Metric | Value |
|--------|------:|
| accuracy | 0.4280497890116415 |
| precision | 0.42807338982619536 |
| recall | 0.9998712169993561 |
| f1 | 0.5994886064972514 |
| roc_auc | 0.5228829147059363 |
| tp | 100932 |
| fp | 134850 |
| tn | 0 |
| fn | 13 |
| pred_positive_rate | 0.9999448673635998 |

After correction, false positives dominate: the model still predicts **1.000** of rows as phishing.

### False-positive characteristic summary (corrected polarity)

Comparing corrected FP (true legitimate / Phi `label=1`, predicted phishing) vs train legitimate:

| Feature / trait | Train legit mean | Corrected FP mean |
|-----------------|-----------------:|------------------:|
| `url_length` | 13.8068 | 27.2286 |
| `domain_length` | 13.8068 | 19.2286 |
| `num_dots` | 1.1125 | 2.1617 |
| `num_digits` | 0.2970 | 0.0506 |
| `digit_ratio` | 0.0244 | 0.0020 |
| `num_hyphens` | 0.1103 | 0.0832 |
| `keyword_hit_count` | 0.0048 | 0.0031 |
| `has_ip_address` | 0.0000 | 0.0000 |
| `has_at_symbol` | 0.0000 | 0.0000 |

Top TLDs among corrected FPs:

- `com`: 68,785
- `org`: 16,524
- `uk`: 6,073
- `net`: 3,998
- `de`: 3,310
- `au`: 2,606
- `jp`: 2,082
- `edu`: 1,856
- `it`: 1,669
- `nl`: 1,536
- `ca`: 1,502
- `fr`: 1,366
- `gov`: 1,276
- `br`: 1,193
- `ru`: 892

Keyword prevalence (any `kw_*` or `keyword_hit_count>0`) on corrected FPs: **0.0031** (train legit: **0.0048**).

Artefact: `false_positive_analysis.csv`.

## 5. Confidence analysis

| Slice | Mean confidence | Median | n |
|-------|----------------:|-------:|--:|
| all_phiusiil | 0.999990 | 1.000000 | 235,795 |
| naive_correct | 0.999989 | 1.000000 | 134,863 |
| naive_incorrect | 0.999991 | 1.000000 | 100,932 |
| corrected_correct | 0.999991 | 1.000000 | 100,932 |
| corrected_incorrect | 0.999989 | 1.000000 | 134,863 |
| corrected_false_positives | 0.999999 | 1.000000 | 134,850 |
| corrected_true_positives | 0.999991 | 1.000000 | 100,932 |
| corrected_true_negatives | nan | nan | 0 |
| corrected_false_negatives | 0.889406 | 0.953839 | 13 |
| naive_false_positives | 0.999991 | 1.000000 | 100,932 |

The model is **confidently wrong** on the large corrected-FP mass: mean confidence remains near 1.0. Figure: `figures/confidence_histograms.png`.

## 6. Dataset characteristic comparison

| Characteristic | Train | PhiUSIIL (raw) |
|----------------|------:|---------------:|
| n_rows | 850,868 | 235,795 |
| class_balance_project_phishing_rate | 0.0613 | 0.4281 (after remap) |
| class_balance_raw_label1_rate | 0.0613 (phishing) | 0.5719 (UCI legitimate) |
| mean_url_length | 16.52 | 35.37 |
| mean_domain_length | 14.22 | 21.47 |
| mean_digit_ratio | 0.0276 | 0.0284 |
| mean_num_hyphens | 0.1593 | 0.3502 |
| mean_keyword_hit_count | 0.0073 | 0.0319 |
| has_scheme_rate | 0.0613 | 1.0000 |
| www_token_rate | 0.0027 | 0.7494 |
| has_ip_address_rate | 0.0001 | 0.0026 |

PhiUSIIL is a substantially different distribution: near-balanced classes under UCI polarity, much longer mean URL length, higher scheme/`www.` prevalence, and different lexical profiles than the Tranco-dominated training legitimate class.

## 7. Root-cause assessment (evidence-linked)

| Candidate cause | Supported? | Evidence |
|-----------------|:----------:|----------|
| Label mismatch | **Yes (primary for published metrics)** | UCI states `1=legitimate`; project uses `1=phishing`; URL spot-checks agree; naive FN=0 / FP≈100k pattern matches inverted scoring of a near-all-positive predictor. |
| Feature engineering mismatch | **No** | Same Catalog v2 extractor; identical feature names/order; no scaling in bundle; zero NaNs; float dtypes aligned. |
| Feature ordering mismatch | **No** | Phi matrix forced to `MODEL_FEATURE_COLUMNS`; bundle feature list equals Catalog Approved list. |
| Dataset distribution shift | **Yes** | Large PSI/KS on core lexical features (max PSI=5.020); length / digit / domain profiles diverge. |
| Model overfitting / training bias | **Yes (behavioural)** | NB08 ceiling on in-distribution split plus near-universal phishing predictions on OOD full URLs; source–label coupling (Tranco↔legit short domains, PhishTank↔phish) documented in project reports. |
| Calibration issues | **Partial / secondary** | Probabilities collapse near 1.0 for almost all Phi rows; this is consistent with overconfident separation learned on training corpus styles, not an isolated post-hoc calibration bug. |
| Other | Evaluation protocol gap | Baseline script consumed Phi labels without polarity remapping. |

## 8. Final conclusion

The unexpectedly poor **reported** PhiUSIIL metrics are **most directly explained by an implementation/evaluation contract error: label polarity incompatibility** between PhiUSIIL (UCI) and this project's phishing-positive encoding.

Separately, **genuine domain shift / dataset incompatibility of lexical style** is also evidence-supported: after remapping labels, accuracy remains poor because the champion model predicts almost every PhiUSIIL URL as phishing with very high confidence. That pattern aligns with training legitimate examples being predominantly short Tranco domains while PhiUSIIL legitimate examples are full `https://www.…` URLs whose Catalog features overlap the phishing-like region of the training feature space.

**Most accurate one-line diagnosis:** evaluation label mismatch inflated the apparent confusion pattern, while residual failure after correction is genuine OOD / training-bias shift—not a Catalog feature-pipeline bug.
