# Email Dataset Language Provenance Audit

**Project:** Adaptive Phishing Detection Framework  
**Task:** Read-only language provenance audit (pre–Notebook 02 policy change)  
**Date (UTC):** 2026-07-25  
**Author:** Banujan Ravishankar  
**Status:** Evidence report only — **no data, eligibility, or notebook modifications**

---

## 1. Executive Summary

Notebook 02 correctly marked **78,601 records** as `REVIEW_REQUIRED` with reason `LANGUAGE_UNKNOWN` because the approved language policy forbids ASCII/Latin heuristics and most sources lack per-record language fields. That outcome is **methodologically correct** given current rules; the provisional pools (`REAL_PHISHING_POOL = 0`, etc.) are therefore **not meaningful training counts** yet.

This audit asks a narrower question: **what defensible source-level language evidence exists**, and is it strong enough to support **English Corpus v1** eligibility without per-message language detection?

### Sources that can **defensibly** receive source-level English evidence (with caveats)

| Source / component | Identity confidence | English evidence strength | Corpus v1 recommendation |
|--------------------|--------------------:|---------------------------|--------------------------|
| **Ling** (ham + spam) | MEDIUM–HIGH | **Strong** (Ling-Spam = Linguist List mail) | **YES** (source-level) |
| **SpamAssassin** (ham + spam) | MEDIUM–HIGH | **Strong–moderate** (English-primary public corpus; rare non-English removed in curation) | **YES** (source-level, note exceptions) |
| **CEAS-08** (ham + spam) | **HIGH** | **Moderate** (US ISP user corpus; English-primary, not documented English-only) | **YES** (source-level, with label-noise caveat) |
| **Nazario** (phishing) | MEDIUM | **Moderate** (US researcher personal phishing inbox; not documented English-only) | **REVIEW** |
| **Enron CSV — ham (`label=0`)** | MEDIUM | **Moderate–strong** (workplace Enron mail context) | **REVIEW → likely YES** |
| **Enron CSV — spam (`label=1`)** | **LOW–MEDIUM** | **Weak / mixed** (spam provenance in this CSV not established) | **NO / REVIEW** |
| **PhishFuzzer** | HIGH (metadata) | **Explicit per-record** | **KEEP_EXPLICIT_METADATA** |
| **Nigerian Fraud** | MEDIUM–HIGH | Mixed (419 letters often English; globally sourced) | **NOT_REQUIRED** (HOLDOUT_OOD) |
| **Phishing Validation** | **HIGH** | Unresolved at source level | **NOT_REQUIRED** (AUXILIARY_ONLY) |

### Bottom line

A **component-level** source-documentation policy can unblock most `REVIEW_REQUIRED` negatives **without** installing a language detector, but **full Corpus v1 language policy is not ready for blanket approval** until humans resolve:

1. **Enron CSV spam-component provenance** (13,976 rows — not raw Enron maildir spam).  
2. **Nazario multilingual risk acceptance** for primary phishing positives.  
3. Whether **English Corpus v1** requires strict English alignment across all training rows (see Section 7).

---

## 2. Dataset-by-Dataset Audit

### 2.1 Nazario

| Field | Value |
|-------|-------|
| **Local dataset** | `datasets/raw/emails/Nazario.csv` |
| **Local row count** | 1,565 |
| **Local schema** | `sender, receiver, date, subject, body, urls, label` (all `label=1`) |
| **Likely original source** | Subset/export of the **José Nazario Phishing Corpus** (`monkey.org/~jose/phishing/`, CC-BY-4.0) |
| **Dataset identity confidence** | **MEDIUM** — row count and schema match derivative exports (e.g. HuggingFace `Nazario.parquet`: 1,565 rows, all label 1); **not** the full multi-thousand-message mbox collection |
| **Collection context** | Researcher-maintained personal phishing inbox; hand-classified; representative not exhaustive (author README) |
| **Language evidence (local project)** | Notebook 01 / registry: **no `language` field**; no in-project English documentation |
| **Language evidence (external)** | Author README describes provenance/classification quality; **does not state English-only**. Secondary papers describe early-2000s phishing campaigns often targeting English-language services, but that is **not** corpus-level documentation from the author |
| **Evidence strength** | **Moderate contextual**, not explicit |
| **Known multilingual risk** | **Moderate** — phishing can be multilingual; full Nazario corpus spans many years; PhishFuzzer overlap shows Nazario-attributed content in multiple languages elsewhere |
| **Recommended language** | `en` *only if* human accepts corpus-level English assumption; otherwise `und` |
| **Recommended language_evidence_source** | `SOURCE_LEVEL_DOCUMENTATION` (conditional) or `UNKNOWN` |
| **Recommended language_confidence** | `SOURCE_LEVEL` (conditional) — not `high` |
| **Corpus v1 consequence** | Primary positive pool blocked until approved; would affect **REAL_PHISHING_POOL** (~1,565 rows minus artifact review) |

---

### 2.2 SpamAssassin

| Field | Value |
|-------|-------|
| **Local dataset** | `datasets/raw/emails/SpamAssasin.csv` (filename spelling frozen) |
| **Local row count** | 5,809 (4,091 ham / 1,718 spam) |
| **Local schema** | `sender, receiver, date, subject, body, label, urls` |
| **Likely original source** | Derivative of **SpamAssassin Public Mail Corpus** (`spamassassin.apache.org/old/publiccorpus/`) |
| **Dataset identity confidence** | **MEDIUM–HIGH** — schema and role match public corpus derivatives; row count **5,809 ≠ 6,047** original total (subset/transformation) |
| **Collection context** | Public benchmark for spam filtering; messages from public fora, direct submissions, newsletters |
| **Language evidence (external)** | Official readme: corpus curated for SpamAssassin testing; **Dec 2002 update explicitly removed a German message** — implies English-primary curation intent. Does **not** state “English only” |
| **Evidence strength** | **Strong–moderate** for English-primary historical benchmark |
| **Known multilingual risk** | **Low–moderate** (curators removed at least one non-English message; no guarantee of zero others) |
| **Recommended language** | `en` |
| **Recommended language_evidence_source** | `SOURCE_LEVEL_DOCUMENTATION` |
| **Recommended language_confidence** | `SOURCE_LEVEL` |
| **Corpus v1 consequence** | Would unblock **LEGITIMATE_POOL** + **SPAM_HARD_NEGATIVE_POOL** for this source (~5,809 rows, subject to dedup/eligibility) |

---

### 2.3 CEAS-08

| Field | Value |
|-------|-------|
| **Local dataset** | `datasets/raw/emails/CEAS_08.csv` |
| **Local row count** | 39,154 (17,312 ham / 21,842 spam) |
| **Local schema** | `sender, receiver, date, subject, body, label, urls` |
| **Likely original source** | **CEAS 2008 Live Spam Challenge** private evaluation corpus (Cormack et al.; CEAS-08) |
| **Dataset identity confidence** | **HIGH** — row counts match published CEAS-08 challenge subset exactly (39,154; 17,312/21,842) across multiple independent aggregations (e.g. seven-dataset bundles, MeAJOR references) |
| **Collection context** | Messages from users of a **major ISP**; labels from recipients via adjudication UI; high label-noise documented |
| **Language evidence (external)** | CEAS/KDD literature describes US ISP user base; **no explicit “English-only corpus” statement found** in primary CEAS-08 challenge documentation accessed |
| **Evidence strength** | **Moderate** (English-primary operational context, not linguistic certification) |
| **Known multilingual risk** | **Low–moderate** for US ISP ca. 2008; non-zero |
| **Recommended language** | `en` |
| **Recommended language_evidence_source** | `SOURCE_LEVEL_DOCUMENTATION` |
| **Recommended language_confidence** | `SOURCE_LEVEL` |
| **Corpus v1 consequence** | Largest negative source (~39,154 rows); would dominate **LEGITIMATE_POOL** / **SPAM_HARD_NEGATIVE_POOL** |

---

### 2.4 Enron CSV

| Field | Value |
|-------|-------|
| **Local dataset** | `datasets/raw/emails/Enron.csv` |
| **Local row count** | 29,767 (15,791 `label=0` / 13,976 `label=1`) |
| **Local schema** | `subject, body, label` only (no sender/date/urls) |
| **Likely original source** | **Processed ham/spam table** from the “seven public email datasets” aggregation lineage — **not** the raw ~500k Enron maildir (Notebook 01 flag: `enron_representation_mismatch`) |
| **Dataset identity confidence** | **MEDIUM** for bundle partition (exact counts match published aggregations); **LOW** for equating to CMU Enron maildir or full Metsis **Enron-Spam** corpus (33,716 messages) |
| **Collection context** | Tabular export used in phishing/spam ML benchmarks; ham-like rows resemble Enron workplace threads; spam-like rows are **not proven** to be Enron-originated |
| **Language evidence** | See **Section 3** (component-specific) |
| **Evidence strength** | **Component-dependent** |
| **Known multilingual risk** | Ham: low–moderate; Spam component: **unknown–moderate** |
| **Recommended language** | **COMPONENT_SPECIFIC** |
| **Recommended language_evidence_source** | `SOURCE_LEVEL_DOCUMENTATION` (ham only, conditional) / `UNKNOWN` (spam until provenance resolved) |
| **Recommended language_confidence** | `SOURCE_LEVEL` (ham) / `unknown` (spam) |
| **Corpus v1 consequence** | Ham-only approval would unblock ~15,791 rows; spam rows (~13,976) should remain `REVIEW_REQUIRED` or `und` until provenance documented |

**Critical:** Notebook 01 already warns this file must **not** be described as “the Enron maildir.” Language claims must inherit from the **actual local CSV lineage**, not corporate Enron branding alone.

---

### 2.5 Ling

| Field | Value |
|-------|-------|
| **Local dataset** | `datasets/raw/emails/Ling.csv` |
| **Local row count** | 2,859 (2,401 ham / 458 spam) |
| **Local schema** | `subject, body, label` |
| **Likely original source** | **Ling-Spam** corpus (Androutsopoulos et al.; Linguist List mail + spam) |
| **Dataset identity confidence** | **MEDIUM–HIGH** — counts close to canonical Ling-Spam (2,893 total: 2,412 ham / 481 spam); small drift consistent with preprocessing/export |
| **Collection context** | Academic spam-filtering benchmark; ham from **Linguist mailing list** |
| **Language evidence (external)** | Original Ling-Spam papers and corpus documentation describe Linguist List email — **English-language linguistics forum**; preprocessing papers explicitly treat non-English letters as out-of-vocabulary |
| **Evidence strength** | **Strong** among email benchmarks |
| **Known multilingual risk** | **Low** |
| **Recommended language** | `en` |
| **Recommended language_evidence_source** | `SOURCE_LEVEL_DOCUMENTATION` |
| **Recommended language_confidence** | `SOURCE_LEVEL` |
| **Corpus v1 consequence** | Would unblock ~2,859 negative rows |

---

### 2.6 Nigerian Fraud

| Field | Value |
|-------|-------|
| **Local dataset** | `datasets/raw/emails/Nigerian_Fraud.csv` |
| **Local row count** | 3,332 (all `label=1`) |
| **Local schema** | `sender, receiver, date, subject, body, urls, label` |
| **Likely original source** | Derivative of **419 / advance-fee fraud** collections (related to CLAIR fraud email repository, 419scam.org aggregators, MeAJOR/Nigerian_Fraud exports) |
| **Dataset identity confidence** | **MEDIUM–HIGH** — 3,332 rows match `Nigerian_Fraud.parquet` derivative exports |
| **Collection context** | Fraud/scam holdout; socially engineered advance-fee letters |
| **Language evidence (external)** | 419 scam literature: ** predominantly English** operational language, but corpora are **globally sourced** with multilingual samples in research datasets |
| **Evidence strength** | **Moderate** for English-primary; not English-only |
| **Known multilingual risk** | **Moderate** |
| **Recommended language** | `en` (documentary) or `und` (strict) |
| **Recommended language_evidence_source** | `SOURCE_LEVEL_DOCUMENTATION` (weak) / `UNKNOWN` (strict) |
| **Recommended language_confidence** | `SOURCE_LEVEL` or `unknown` |
| **Corpus v1 consequence** | **NOT_REQUIRED_FOR_INITIAL_TRAINING** — already `HOLDOUT_OOD`; document for future OOD evaluation only |

---

### 2.7 Phishing Validation Emails

| Field | Value |
|-------|-------|
| **Local dataset** | `datasets/raw/emails/Phishing_validation_emails.csv` |
| **Local row count** | 2,000 (1,000 Safe / 1,000 Phishing; **100 unique texts**) |
| **Local schema** | `Email Text, Email Type` |
| **Likely original source** | **Zenodo / University of Twente — “Phishing validation emails dataset”** (2024) |
| **Dataset identity confidence** | **HIGH** — file size 203,107 bytes; **MD5 `1bf8ec0fe3f67e12dd275ce5b2b91b69`** matches Zenodo record exactly |
| **Collection context** | Post-training validation set; mix of real and synthetic emails |
| **Language evidence (external)** | Authors describe ML validation use; **no explicit corpus language field or English-only claim** |
| **Evidence strength** | **Insufficient** for source-level English certification |
| **Known multilingual risk** | Unknown |
| **Recommended language** | `und` or implicit English-only if human accepts validation purpose |
| **Recommended language_evidence_source** | `UNKNOWN` |
| **Recommended language_confidence** | `unknown` |
| **Corpus v1 consequence** | **NOT_REQUIRED** — `AUXILIARY_ONLY` |

---

### 2.8 PhishFuzzer

| Field | Value |
|-------|-------|
| **Local dataset** | `datasets/raw/emails/PhishFuzzer_emails_original_seed_v1.json` |
| **Local row count** | 3,300 |
| **Local schema** | Includes explicit `Language` field |
| **Likely original source** | Project synthetic/curated seed (PhishFuzzer) |
| **Dataset identity confidence** | **HIGH** (project-controlled) |
| **Collection context** | Mixed Type ∈ {Phishing, Valid, Spam}; audited non-Nazario phishing subset |
| **Language evidence** | **EXPLICIT_RECORD_METADATA** — do **not** replace with source-level English |
| **Evidence strength** | **High where metadata present** |
| **Known multilingual risk** | **Confirmed** — explicit non-English values exist |

#### Explicit Language value counts (all 3,300 rows)

| Language | Count |
|----------|------:|
| en | 3,194 |
| no | 29 |
| ja | 15 |
| fr | 12 |
| pt | 11 |
| da | 7 |
| hu | 5 |
| unknown | 5 |
| sv | 4 |
| de | 3 |
| es | 3 |
| vi | 2 |
| bn | 2 |
| (others) | 1 each |

#### CLEAR_PHISHING audited subset (63 rows)

| Language | Count |
|----------|------:|
| **en** | **57** |
| **no** | **4** |
| **hu** | **2** |

**Non-English CLEAR_PHISHING:** **6 / 63** (already excluded as `CONFIRMED_NON_ENGLISH` in Notebook 02 when eligible otherwise).

**Recommended handling:** `KEEP_EXPLICIT_METADATA`; English supplementary pool uses `language=en` only (current NB02 logic is correct).

---

## 3. Enron Component Analysis

The local `Enron.csv` is a **two-component ham/spam table**, not homogeneous Enron maildir data.

| Component | Rows | Likely content | Language evidence | Recommendation |
|-----------|-----:|----------------|-------------------|----------------|
| **Ham (`label=0`)** | 15,791 | Enron-workplace-style legitimate mail (threads, internal business correspondence) | CMU/WAC Enron corpus documented as **English workplace communication**; local samples are English business text | **Conditional `en` / SOURCE_LEVEL_DOCUMENTATION** — approve separately from spam |
| **Spam (`label=1`)** | 13,976 | Unknown mix — **not established** as Enron-sourced | Metsis *Enron-Spam* paper: spam collected from **SpamAssassin, honeypots, Bruce Guenter collection, authors’ own spam** — multilingual spam possible. **Our CSV’s spam rows are not verified to match that paper’s partition** | **`und` / REVIEW_REQUIRED** until spam lineage of this exact CSV is documented |

**Do not infer:** “Enron ⇒ English ⇒ entire CSV is English.”

**Notebook 01 alignment:** `enron_representation_mismatch` risk flag supports treating ham and spam provenance separately.

---

## 4. PhishFuzzer Explicit Language Analysis

See Section 2.8. Summary:

- Continue **`language_evidence_source = EXPLICIT_RECORD_METADATA`**.  
- **57** CLEAR_PHISHING rows are explicitly English-eligible.  
- **6** CLEAR_PHISHING rows are explicitly non-English (`no`, `hu`) — retain exclusion from English Corpus v1 unless policy changes.  
- **5** rows corpus-wide have `Language=unknown` — require explicit disposition (review or exclude), not source-level English inheritance.

---

## 5. Training-Relevant Language Decision Table

| dataset | semantic_component | records | identity_confidence | recommended_language | evidence_source | confidence | initial_training_relevant | recommendation |
|---------|-------------------|--------:|--------------------|--------------------|-----------------|------------|---------------------------|----------------|
| nazario | phishing (all) | 1,565 | MEDIUM | en (conditional) / und | SOURCE_LEVEL_DOCUMENTATION / UNKNOWN | SOURCE_LEVEL | YES (positives) | **REVIEW** |
| spamassassin | ham | 4,091 | MEDIUM–HIGH | en | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | YES | **YES** |
| spamassassin | spam | 1,718 | MEDIUM–HIGH | en | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | YES | **YES** |
| ceas_08 | ham | 17,312 | HIGH | en | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | YES | **YES** |
| ceas_08 | spam | 21,842 | HIGH | en | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | YES | **YES** |
| enron_csv | ham (label=0) | 15,791 | MEDIUM | en | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | YES | **REVIEW → likely YES** |
| enron_csv | spam (label=1) | 13,976 | LOW–MEDIUM | und | UNKNOWN | unknown | YES | **NO / REVIEW** |
| ling | ham | 2,401 | MEDIUM–HIGH | en | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | YES | **YES** |
| ling | spam | 458 | MEDIUM–HIGH | en | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | YES | **YES** |
| nigerian_fraud | fraud_scam | 3,332 | MEDIUM–HIGH | en or und | SOURCE_LEVEL_DOCUMENTATION / UNKNOWN | SOURCE_LEVEL / unknown | NO (HOLDOUT) | **NOT_REQUIRED** |
| phishing_validation | auxiliary | 2,000 | HIGH | und | UNKNOWN | unknown | NO (AUXILIARY) | **NOT_REQUIRED** |
| phishfuzzer | CLEAR_PHISHING (en) | 57 | HIGH | en | EXPLICIT_RECORD_METADATA | high | YES (supplementary) | **YES** (already in NB02) |
| phishfuzzer | CLEAR_PHISHING (non-en) | 6 | HIGH | no/hu | EXPLICIT_RECORD_METADATA | high | NO | **EXCLUDE** (already in NB02) |
| phishfuzzer | other rows | 3,237 | HIGH | per metadata | EXPLICIT_RECORD_METADATA | high | mostly NO | **KEEP_EXPLICIT_METADATA** |

---

## 6. Sources / Evidence

| Source | Organization / authors | URL | Claim supported | Evidence quality |
|--------|------------------------|-----|-----------------|------------------|
| Nazario Phishing Corpus README | José Nazario | https://monkey.org/~jose/phishing/README.txt | Personal hand-classified phishing inbox; representative; **no language scope stated** | **Primary** (author) |
| SpamAssassin Public Corpus readme | SpamAssassin / Justin Mason | https://spamassassin.apache.org/old/publiccorpus/readme.html | Benchmark spam/ham corpus; **removed German message** in curation | **Primary** (maintainer) |
| CEAS-08 corpus description | Gordon V. Cormack et al. | https://cormack.uwaterloo.ca/kdd09.pdf | 39,154-message ISP user corpus; label noise; US ISP context | **Primary** (research paper using CEAS-08) |
| Ling-Spam corpus documentation | I. Androutsopoulos et al. | Androutsopoulos et al., ECML 2000; corpus pages at AUEB (`ion/data/lingspam`) | Ham from **Linguist List**; standard English spam benchmark | **Primary** (original corpus authors) |
| Enron Email Dataset (CMU) | CALO / CMU | https://www.cs.cmu.edu/~enron/ | ~500k workplace emails; English NLP use; **not our CSV** | **Primary** for Enron maildir only |
| Enron-Spam dataset paper | Metsis, Androutsopoulos, Paliouras (CEAS 2006) | https://nes.aueb.gr/ipl/nlp/pubs/ceas2006_paper.pdf | Ham from Enron users; **spam from multiple external spam sources** | **Primary** for Enron-Spam corpus (33,716), not verified for our 29,767 CSV |
| Seven-dataset aggregation README | Jinqiang Ding et al. (HF mirror) | https://huggingface.co/datasets/JinqiangDing/seven-phishing-email-datasets | **Exact row counts** for CEAS/Enron/Ling/Assassin partitions | **Secondary** (identity linkage only) |
| Nazario/Nigerian derivative counts | puyang2025/phish-email-datasets | https://huggingface.co/datasets/puyang2025/phish-email-datasets | Nazario 1,565 / Nigerian 3,332 schema match | **Secondary** (identity linkage) |
| Phishing validation emails | Miltchev, Rangelov, Genchev (2024) | https://doi.org/10.5281/zenodo.13474746 | 2,000 validation emails; MD5 match | **Primary** (dataset authors) |
| CLAIR fraud email collection | Dragomir Radev | https://www.aclweb.org/aclwiki/CLAIR_collection_of_fraud_email_(Repository) | Nigerian fraud letters collection | **Primary** (fraud corpus, not exact row match) |
| 419 scam corpus paper | Isacenkova et al. | https://doi.org/10.1186/1687-417x-2014-4 | 419 scams often English; globally sourced | **Secondary** (Nigerian fraud context) |
| MeAJOR corpus paper | GECAD / ISEP | https://arxiv.org/html/2507.17978v2 | Multi-source email corpora; language detection in preprocessing | **Secondary** (lineage context) |
| Notebook 01 registry & summary | This project | `reports/email_dataset_study/` | Schemas, counts, `enron_representation_mismatch`, no language fields | **Primary** (local) |

**Not used as primary evidence:** Kaggle descriptions, sample email inspection, ASCII ratios, or “looks English” previews.

---

## 7. Language Policy Recommendation

### 7.1 Should Corpus v1 require confirmed English for every training record?

**Recommendation for human approval:** Adopt a **tiered English Corpus v1 policy**:

1. **Tier A — Explicit metadata (`EXPLICIT_RECORD_METADATA`):** Required for PhishFuzzer supplementary positives; exclude confirmed non-English (`CONFIRMED_NON_ENGLISH`).  
2. **Tier B — Source-level documentation (`SOURCE_LEVEL_DOCUMENTATION`, `language_confidence=SOURCE_LEVEL`):** Accept for **well-identified historical benchmarks** where identity confidence is MEDIUM–HIGH or higher: **Ling, SpamAssassin, CEAS-08**, and **conditionally Nazario + Enron ham**.  
3. **Tier C — Unknown (`und`):** Retain `REVIEW_REQUIRED` for **Enron spam component** until CSV spam provenance is documented; retain strict `und` for auxiliary/holdout unless needed later.

**Do not require per-record language detection for Tier B**, provided the dissertation explicitly states that some historical corpora inherit **corpus-level English eligibility** from authoritative dataset documentation rather than per-message identification.

### 7.2 Trade-offs

| Approach | Advantages | Risks |
|----------|------------|-------|
| **Source-level English (Tier B)** | Unblocks 65k+ negatives; reproducible; academically common for Ling/SpamAssassin/CEAS; no new dependencies | Residual multilingual messages; dissertation must acknowledge corpus-level assumption |
| **Per-record detector** | Finer filtering | Violates current NB02 v1 constraint; detector choice becomes research variable; false positives/negatives |
| **Retain all as `und`** | Maximally conservative | Blocks all meaningful pool counts; over-penalizes well-documented benchmarks |
| **No English filter** | Maximum data | Language shortcut risk when positives are mostly English (see Section 9) |

### 7.3 Is strict English filtering necessary?

**Recommended position:** **Yes for English Corpus v1**, but implemented via **Tier A + Tier B**, not message-level guessing.

Rationale:

- Project scope is **English phishing detection** with mostly English positives.  
- Allowing undocumented multilingual negatives while positives are English creates **language-class skew** (Section 9).  
- Source-level documentation is sufficient for **standard spam benchmarks**; Enron spam and Nazario need explicit human acceptance.

**Do not change Notebook 02 policy in this audit** — present for approval only.

---

## 8. Expected Notebook 02 Impact (Estimate Only)

**Without rerunning Notebook 02**, if humans **approve Tier B** as described:

| Current REVIEW_REQUIRED group | Approx. records | Could become ELIGIBLE (language only) |
|------------------------------|----------------:|----------------------------------------|
| CEAS-08 all | 39,154 | **Yes** (~39,154) |
| SpamAssassin all | 5,809 | **Yes** (~5,809) |
| Ling all | 2,859 | **Yes** (~2,859) |
| Nazario all | 1,565 | **Conditional YES** (~1,565 if Nazario approved) |
| Enron ham only | 15,791 | **Conditional YES** (~15,791 if ham approved) |
| Enron spam | 13,976 | **No** (remain REVIEW/und until provenance resolved) |
| Phishing validation | 2,000 | **No** (AUXILIARY_ONLY unchanged) |
| Nigerian fraud | 3,332 | **No** (HOLDOUT_OOD unchanged) |
| PhishFuzzer (non-audited / excluded types) | — | No change (already dispositioned) |

**Upper-bound language-only unblock (all approvals except Enron spam):** ~**65,178** records moving from `LANGUAGE_UNKNOWN` review to eligible *from a language perspective*.

**Not estimated here (requires NB02 rerun):** post-dedup canonical counts, campaign-threshold quarantine, artifact review, exact pool totals after `NON_CANONICAL_DUPLICATE`, etc.

**Current supplementary positives (56)** would remain ~56 (explicit English CLEAR minus non-English exclusions).

---

## 9. Source-Shortcut Risk

Notebook 02 source-shortcut diagnostics already show strong **metadata shortcuts** (Enron/Ling missing sender/receiver; CEAS URL saturation; PhishFuzzer synthetic patterns).

**Language as an additional shortcut channel:**

| Risk | Mechanism | Mitigation |
|------|-----------|------------|
| **Language skew** | English positives (Nazario + PhishFuzzer CLEAR) vs multilingual negatives if any source retains non-English mail | Tier B only on English-documented benchmarks; explicit non-English exclusion for PhishFuzzer |
| **Source × language correlation** | CEAS dominates negatives (~50%); if CEAS English assumption wrong, model learns CEAS language register | Document CEAS assumption; monitor cross-source near-dup review |
| **Enron spam uncertainty** | If spam rows include non-English bulk spam while ham is English corporate text, **`label` correlates with language** | **Do not approve Enron spam** without provenance; split components in policy |
| **Validation set** | 100 templates × 20 duplicates — language irrelevant to training but could mislead auxiliary eval | Keep AUXILIARY_ONLY |

Language filtering **reduces** one shortcut path but **does not replace** source-shortcut diagnostics or deduplication review.

---

## 10. Unresolved Sources / Components

1. **Enron.csv spam component (`label=1`, 13,976 rows)** — spam provenance in this exact CSV not traced to an authoritative document.  
2. **Nazario.csv** — subset identity to full Nazario mbox; **no author-stated English scope**.  
3. **SpamAssassin local subset (5,809 vs 6,047)** — transformation lineage not fully documented in-project.  
4. **Ling local subset (2,859 vs 2,893)** — minor row drift; original partition mapping not frozen.  
5. **Phishing validation emails** — language scope not stated by authors (auxiliary only).  
6. **Nigerian fraud** — multilingual content possible (holdout documentation only).

---

## 11. Human Approval Required

Before modifying Notebook 02 language logic, approve:

1. **Adopt Tier B source-level English** for Ling, SpamAssassin, CEAS-08? (YES/NO each)  
2. **Accept Nazario** as source-level English for REAL_PHISHING_POOL? (YES/NO)  
3. **Accept Enron ham (`label=0`)** as source-level English? (YES/NO)  
4. **Disposition of Enron spam (`label=1`)** — remain REVIEW/und, exclude from English v1, or investigate provenance first?  
5. **English Corpus v1 tiered policy** (Section 7) — adopt as dissertation policy? (YES/NO)  
6. **PhishFuzzer `Language=unknown` (5 rows)** — review, exclude, or treat as non-English?  
7. **Dissertation wording** for corpus-level vs message-level language eligibility  

---

## 12. Files Created

| Path | Purpose |
|------|---------|
| `reports/email_preprocessing/language_provenance_audit.md` | This audit report |

---

## 13. Files Modified

**None.** Read-only audit — no notebooks, raw data, manifests, or eligibility fields were changed.

---

## Final Recommendation Table

| SOURCE / COMPONENT | LANGUAGE DECISION | EVIDENCE TYPE | CONFIDENCE | APPROVE FOR CORPUS V1? |
|--------------------|-------------------|---------------|------------|------------------------|
| Nazario (phishing) | `en` conditional | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **REVIEW** |
| SpamAssassin ham | `en` | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **YES** |
| SpamAssassin spam | `en` | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **YES** |
| CEAS-08 ham | `en` | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **YES** |
| CEAS-08 spam | `en` | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **YES** |
| Enron CSV ham | `en` conditional | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **REVIEW** |
| Enron CSV spam | `und` | UNKNOWN | unknown | **NO** |
| Ling ham | `en` | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **YES** |
| Ling spam | `en` | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **YES** |
| Nigerian Fraud | documentary `en` or `und` | SOURCE_LEVEL / UNKNOWN | SOURCE_LEVEL | **N/A** (HOLDOUT) |
| Phishing Validation | `und` | UNKNOWN | unknown | **N/A** (AUXILIARY) |
| PhishFuzzer CLEAR `en` | `en` | EXPLICIT_RECORD_METADATA | high | **YES** |
| PhishFuzzer CLEAR non-`en` | keep metadata | EXPLICIT_RECORD_METADATA | high | **NO** |
| PhishFuzzer other | per `Language` field | EXPLICIT_RECORD_METADATA | high | **KEEP_EXPLICIT_METADATA** |

---

## Policy Readiness Statement

### **LANGUAGE POLICY NOT READY FOR FULL APPROVAL**

A **partial, component-level policy package is ready for review**, but blanket approval is blocked by:

- **Enron CSV spam-component provenance** (13,976 rows), and  
- **Nazario English scope** lacking explicit author documentation.

Once humans approve the Section 11 decisions, Notebook 02 language rules may be updated in a **separate, authorized implementation step** — not in this audit.

---

**END OF AUDIT — STOP (no implementation)**
