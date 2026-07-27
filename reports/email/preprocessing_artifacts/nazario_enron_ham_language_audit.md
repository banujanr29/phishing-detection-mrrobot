# Targeted Language Provenance Audit — Nazario & Enron Ham

**Project:** Adaptive Phishing Detection Framework  
**Task:** Targeted read-only investigation (supplements `language_provenance_audit.md`)  
**Date (UTC):** 2026-07-26  
**Author:** Banujan Ravishankar  
**Status:** Evidence report only — **no data, eligibility, notebook, or manifest modifications**

---

## 1. Executive Decision

| Component | Decision |
|-----------|----------|
| **Nazario** (`Nazario.csv`, 1,565 rows) | **INSUFFICIENT** — do **not** apply `language=en` via `SOURCE_LEVEL_DOCUMENTATION` without follow-up |
| **Enron ham** (`Enron.csv`, `label=0`, 15,791 rows) | **APPROVE** — defensible `language=en`, `language_evidence_source=SOURCE_LEVEL_DOCUMENTATION`, `language_confidence=SOURCE_LEVEL` |
| **Enron spam** (`Enron.csv`, `label=1`, 13,976 rows) | **UNCHANGED — NOT APPROVED** — retain `language=und`, `language_evidence_source=UNKNOWN` |

**Policy lock status:** **LANGUAGE POLICY STILL REQUIRES FOLLOW-UP** (blocked by Nazario primary-positive pool).

---

## 2. Nazario Identity

| Field | Finding |
|-------|---------|
| **Local path** | `datasets/raw/emails/Nazario.csv` |
| **Local rows** | **1,565** (all `label=1`) |
| **Local schema** | `sender, receiver, date, subject, body, urls, label` |
| **SHA-256** | `b8fbc4158fbdfaff1ed98584c43d72e283c6352d7ade4d457d34c1d79488d184` (Notebook 01 registry) |
| **Likely original corpus** | **José Nazario Phishing Corpus** (`https://monkey.org/~jose/phishing/`, CC-BY-4.0) |
| **Local file type** | **Derivative tabular export**, not a direct mirror of the author’s mbox archive |
| **Transformation evidence** | Row count, column set, and label distribution match **`Nazario.parquet`** in `puyang2025/phish-email-datasets` (1,565 rows, `{1: 1565}`, seven columns) — a secondary export lineage, not the author’s native mbox distribution |
| **Original corpus scale** | Author archive lists multiple mbox files (`phishing0.mbox` … `private-phishing4.mbox`, annual `phishing-YYYY` folders); MeAJOR cites **11,527** Nazario messages after their ingestion; Park & Taylor (2015) used **4,558** Nazario messages before deduplication — all substantially larger than 1,565 |
| **Collection period (local dates)** | Raw `date` strings span roughly **2015–2022** (e.g. `Fri, 30 Oct 2015 …` through `Wed, 21 Dec 2022 …`); author archive includes messages from mid-2000s onward |
| **Original format** | Unix **mbox** (author hosting); local CSV is a parsed/flattened derivative |
| **Semantic role (Notebook 01)** | Primary historical phishing-positive source (`PRIMARY_CANDIDATE`) |
| **`identity_confidence`** | **MEDIUM** — strong match to a known 1,565-row derivative export and to Nazario-family schema/content, but **not** traceable to a single named author release of exactly 1,565 messages |

**Important:** Filename alone does not prove identity. Identity is supported by schema/row-count match to published derivative exports and by content structure (phishing-only, header fields, `jose@monkey.org` receiver on some rows), not by assuming all Nazario-labelled files are equivalent.

---

## 3. Nazario Language Evidence

### 3.1 Primary-source evidence

| Source | What it establishes | Language claim? | Strength |
|--------|---------------------|-----------------|----------|
| **Nazario README** (José Nazario, `monkey.org/~jose/phishing/README.txt`) | Personal inbox; hand-classified; representative not exhaustive; CC-BY-4.0 | **No language scope stated** | **PRIMARY_STRONG** (author provenance); **no English certification** |
| **Nazario archive index** (`monkey.org/~jose/phishing/`) | Long-running mbox collection, continuously updated | No language documentation | **PRIMARY_STRONG** (identity/hosting) |

The author documentation supports **what** the corpus is (personal phishing inbox) but **does not** state that messages are English-only, English-primary, or collected for an English-language benchmark.

### 3.2 Secondary evidence (not upgraded to explicit English scope)

| Source | Claim | Why it is insufficient alone |
|--------|-------|------------------------------|
| **Park & Taylor (2015)** — *Using Syntactic Features for Phishing Detection* (`arxiv.org/abs/1506.00037`) | Used Nazario corpus; after preprocessing **“non-English emails in case of phishing corpus, which were removed”** | Confirms **multilingual content exists in Nazario-family data** used by researchers — opposite of an English-only corpus claim |
| **MeAJOR paper / PMC record** (GECAD, 2025) | Nazario sourced from author’s personal inbox; author located in **Michigan, USA** | Geographic/provenance context only; **does not** document message language |
| **MeAJOR size table** | Nazario Phishing Corpus listed at 11,527 emails | Lineage/scale context; not language evidence |
| English-language phishing research citing Nazario | Corpus used in English NLP papers | **PRIMARY_INDIRECT** at best — research language ≠ corpus language scope |

### 3.3 Contradictory evidence

1. **Published preprocessing of Nazario:** Park & Taylor explicitly removed **non-English emails** from the Nazario phishing set — primary evidence that the broader Nazario corpus is **not linguistically homogeneous**.
2. **Local read-only sanity audit** (deterministic, not a language classifier):
   - **2** mbox folder-internal artifact rows (`DON'T DELETE THIS MESSAGE -- FOLDER INTERNAL DATA`) — corpus hygiene issue, not language evidence.
   - **126** rows with **RFC 2047 encoded-word** subjects/bodies (`=?utf-8?…`) — encoding artifact; may wrap English or other languages; **not counted as English proof or disproof**.
   - **55** rows with **visible CJK** characters in body (decoded/plain text regions).
   - **9** rows with **visible Cyrillic** in body.
   - **2** rows with **visible Arabic** in body.
   - Example row 100: subject uses UTF-8 encoded-word form; body contains CJK/plain-text phishing content delivered to `jose@monkey.org`.
3. **PhishFuzzer overlap (context only):** Nazario-attributed rows elsewhere in the project carry explicit non-English metadata (`no`, `hu`, etc.) — supports that Nazario-family content is not uniformly English, but PhishFuzzer is **not** used here as Nazario.csv language proof.

### 3.4 Limitations

- Local file is a **1,565-row subset**; full Nazario archive is larger and spans many years/locales of phishing campaigns.
- RFC 2047 encoded headers were **not** decoded for language inference (would approach automatic linguistic classification).
- Inspecting that samples “look English” was **not** used as primary evidence.
- No contact was made with the corpus author to clarify language scope.

---

## 4. Nazario Local Sanity Check

| Item | Detail |
|------|--------|
| **Method** | Deterministic full-corpus scan for (a) known mbox artifacts, (b) RFC 2047 markers, (c) visible non-Latin script blocks in subject/body excluding encoded-word prefixes; plus fixed-seed qualitative sample (seed=42, n=20) for face validity only |
| **Scope** | All 1,565 rows read-only |
| **Primary language classifier?** | **No** — explicit contradiction search only |
| **Observations** | Predominantly English-looking phishing templates in sample; material non-English visible text in **≥66** rows (CJK/Cyrillic/Arabic categories); 2 folder-artifact rows flagged elsewhere in NB02 as `nazario_artifact_v1_dont_delete_folder` |
| **Empty fields** | 2 empty bodies, 4 empty subjects, 96 missing receivers |

**Explicit statement:** Local inspection was **not** used as the primary language classifier. Observed multilingual content **contradicts** a strict English-only source-level claim but does **not** by itself justify automatic `language=en` on remaining rows.

---

## 5. Nazario Final Recommendation

**Decision code:** `NAZARIO_INSUFFICIENT_EVIDENCE`

| Field | Recommended value |
|-------|-------------------|
| `language` | **`und`** (retain until follow-up) |
| `language_evidence_source` | **`UNKNOWN`** |
| `language_confidence` | **`unknown`** |

**Corpus v1 consequence:** **REAL_PHISHING_POOL remains blocked** for Nazario rows (~1,565 raw; ~1,552 canonical after existing dedup/artifact rules per NB02 balance diagnostics). Supplementary English positives remain limited to PhishFuzzer explicit-metadata subset (~57 CLEAR `en` rows before dedup).

**Why source-level English is not defensible today:**

- Author primary documentation does **not** characterize linguistic scope.
- Independent primary research using Nazario documents **non-English messages** in the corpus family.
- Local contradiction audit finds **non-trivial visible multilingual content** without needing a language detector.
- Approving `SOURCE_LEVEL` English would require treating a US researcher’s inbox as implicitly English-only — the same reasoning explicitly rejected for Enron in the broad audit.

**What is missing:** Either (a) author-stated corpus language scope, or (b) a documented, reproducible per-record / stratified language verification protocol for this 1,565-row export.

---

## 6. Enron CSV Identity

Local `Enron.csv` **cannot** automatically inherit provenance from the CMU Enron maildir (~500k messages) because:

1. **Schema mismatch:** local file has only `subject, body, label` — no sender, date, folder, or employee identifiers.
2. **Row-count mismatch:** 29,767 rows ≠ ~500k maildir, ≠ Metsis **Enron-Spam** 33,716, ≠ common MWiechmann export totals (~33,665).
3. **Notebook 01 flag:** `enron_representation_mismatch` — tabular benchmark export, not raw maildir.
4. **Mixed components:** same CSV combines `label=0` (ham-like) and `label=1` (spam-like) without documenting how spam was sourced.

Language inheritance must follow **this CSV’s benchmark lineage**, not corporate Enron branding alone.

---

## 7. Enron Ham Lineage

| Field | Finding |
|-------|---------|
| **Component** | `label=0` → **15,791** rows |
| **Bundle identity** | Row counts **exactly match** the `Enron` partition of the **Seven Phishing/Spam Email Datasets** aggregation (`15,791` ham / `13,976` spam / `29,767` total) across multiple Hugging Face mirrors (`puyang2025/seven-phishing-email-datasets`, `JinqiangDing/seven-phishing-email-datasets`, etc.) |
| **Likely construction** | Preprocessed CSV extracted from the seven-dataset `data_raw/Enron.csv` lineage, labelled “Enron email corpus–derived” in bundle README — **not** a direct export of the full CMU maildir |
| **Ham content linkage** | Strong Enron-workplace lexical markers in ham rows: **7,052 / 15,791** bodies mention “enron”; subjects/bodies contain energy-trading vocabulary (`hpl nom`, `enron actuals`, pipeline/gas scheduling language) consistent with **Enron employee legitimate mail** |
| **Spam component (out of scope)** | 13,976 `label=1` rows are **not** audited here; Metsis *Enron-Spam* documents spam from external sources (SpamAssassin, honeypots, etc.) — a **different** construction from unverified spam rows in this CSV |
| **`ham_identity_confidence`** | **MEDIUM** — exact benchmark partition match plus strong internal content evidence for Enron workplace ham; **not HIGH** because intermediate transformation scripts / exact upstream Enron subset name are not primary-documented for this file |

**Assessment:** `label=0` is **defensibly Enron legitimate workplace mail** within the benchmark partition, not a mixed arbitrary ham source — but provenance is **CSV/benchmark-level**, not raw-maildir-level.

---

## 8. Enron Ham Language Evidence

### Evidence supporting English-primary workplace corpus treatment

| Source | Claim supported | Strength |
|--------|-----------------|----------|
| **CMU Enron Email Dataset** (`cs.cmu.edu/~enron/`) | ~500k messages from ~150 **US Enron employees**; workplace email for NLP/email research | **PRIMARY_STRONG** for **Enron workplace mail genre** (not this CSV directly) |
| **WAC Enron corpus description** | 1998–2002 **US workplace communication** among Enron employees | **SECONDARY_STRONG** contextual English-primary professional email domain |
| **Seven-dataset README** | `Enron.csv` partition described as “Enron email corpus–derived” ham/spam table | **SECONDARY_STRONG** for **identity/partition**, not explicit language |
| **Local ham contradiction audit** | **0 / 15,791** rows with visible CJK/Cyrillic/Arabic script blocks in subject/body | **Local contradiction check** — no material multilingual contradiction found |

### Limitations

- CMU documentation does **not** state “100% English” or “English-only”.
- US corporate context supports **English-primary operational domain**, not per-message certainty.
- This ham subset lacks employee/folder metadata to prove every row is Enron-employee-authored (though content strongly supports it).

### Contradictory evidence

**None material** from metadata fields (none present) or visible non-Latin script scan.

Fixed-seed sample inspection (secondary): ham subjects such as `hpl nom for may 25 , 2001`, `re : nom / actual vols for 24 th` — consistent with English Enron operations mail; **not used as primary proof**.

---

## 9. Enron Ham Local Sanity Check

| Item | Detail |
|------|--------|
| **Method** | Full read-only scan of 15,791 ham rows for visible non-Latin scripts; summary marker counts (`enron`, energy-trading terms); small qualitative sample |
| **ASCII/Latin percentage** | **Not used** (forbidden as decision rule) |
| **Language detector** | **Not used** |
| **Results** | 0 visible CJK/Cyrillic/Arabic contradictions; 7,052 Enron mentions; median body length 768 chars; 0 empty bodies |
| **Primary classifier?** | **No** |

---

## 10. Enron Ham Final Recommendation

**Decision code:** `ENRON_HAM_APPROVE_SOURCE_LEVEL_ENGLISH`

| Field | Recommended value |
|-------|-------------------|
| `language` | **`en`** |
| `language_evidence_source` | **`SOURCE_LEVEL_DOCUMENTATION`** |
| `language_confidence` | **`SOURCE_LEVEL`** |

**Corpus v1 consequence:** Would unblock **~15,791 raw ham rows** before existing dedup/eligibility rules (NB02 reported ~29,424 total `enron_csv` canonical rows — ham and spam combined — so ham-only approval affects roughly half of that source’s manifest rows).

**Negative-pool note:** Approval **adds workplace-domain diversity** but is **not required** for Corpus v1 negative sufficiency — CEAS-08, SpamAssassin, and Ling already provide **~47,822** approved-negative raw rows under the broad audit. Enron ham exclusion would **not materially undermine** negative diversity.

---

## 11. Enron Spam Status

**Unchanged from broad audit:**

| Field | Value |
|-------|-------|
| `language` | **`und`** |
| `language_evidence_source` | **`UNKNOWN`** |
| `language_confidence` | **`unknown`** |
| Corpus v1 | **NOT APPROVED** — remain `REVIEW_REQUIRED` / excluded from English training pool until spam provenance of this exact CSV is documented |

No new evidence was gathered for the spam component in this task.

---

## 12. Dissertation Language-Evidence Standard

### Question

Does `SOURCE_LEVEL_DOCUMENTATION` require proof that **100%** of individual emails are English?

### Recommended standard (defensible, not weakened to unblock data)

**No.** Corpus v1 should **not** require per-record linguistic certainty for Tier B sources.

Instead, adopt:

| Tier | Mechanism | What it proves |
|------|-----------|----------------|
| **EXPLICIT_RECORD_METADATA** | Per-record field (e.g. PhishFuzzer `Language`) | Record-level assignment with traceable evidence source |
| **SOURCE_LEVEL_DOCUMENTATION** | Authoritative corpus documentation + identity confidence | The **documented scope** of the corpus/component is an **English-primary or English-domain benchmark** suitable for an **English-scoped experiment** |

**Tier B does require:**

1. **Identity confidence ≥ MEDIUM** linking the local component to the documented corpus.
2. **Primary or strong secondary documentation** of corpus purpose/collection context supporting English-primary use (explicit statement **or** well-established benchmark context — e.g. Linguist List, US ISP user mail, US workplace Enron mail).
3. **No material contradictory evidence** that the component is multilingual-by-design or documented as mixed-language.
4. Dissertation text explicitly stating that Tier B is **corpus-level**, not per-message forensic certainty, and acknowledging residual multilingual tail risk where applicable.

**Tier B does not permit:**

- “Organization is American ⇒ English” without corpus documentation.
- Sample inspection / ASCII ratios as primary evidence.
- Ignoring primary-source evidence of multilingual content (Nazario case).

**Application here:**

- **Enron ham:** meets Tier B — workplace Enron mail context + no material contradiction.
- **Nazario:** **fails Tier B** — no author language scope + documented non-English content in Nazario-family corpora + local visible multilingual rows.

---

## 13. Fallback Plan (Nazario unresolved)

Because Nazario dominates the historical phishing-positive pool, if source-level English remains unavailable:

| Option | Methodological defensibility | Reproducibility | False exclusion risk | Complexity | Effect on ~1.5k positive pool |
|--------|------------------------------|-----------------|----------------------|------------|-------------------------------|
| **A. Targeted manual language audit** | High if protocolized (sample + adjudication rules + inter-rater log) | High | Low false exclusion; labor-intensive | Low dependency | Could recover most rows; slow |
| **B. Validated per-record language ID** | Moderate–high if tool/version frozen and evaluated on sample | High if tool pinned | Detector bias/exclusion error | Medium (model + threshold governance) | Could label all 1,565; introduces new research variable |
| **C. Hybrid: source-level + detector for uncertain rows** | **Best balance** for dissertation | High with frozen rules | Lower than blind detector on all rows | Medium | Preserve clearly English rows; quarantine RFC2047/CJK/contradiction set (~66+ visible + encoded subset) |
| **D. Alternate positive corpus** | High if corpus has explicit English scope | Depends on new source | Low if well documented | High (scope change) | Replaces Nazario role; may reduce campaign diversity |

**Recommended next step (design only — not implemented):** **Option C (hybrid)** — retain Nazario as primary source but route **contradiction-flagged rows** (mbox artifacts, visible non-Latin script, undecoded RFC2047 headers) to manual review or frozen detector pass; document exclusion counts reproducibly. Option A alone is acceptable if detector use remains forbidden.

---

## 14. Expected Corpus Impact

*Approximate raw-level language-only unblock before existing NB02 dedup, artifact rules, near-duplicate policy, and pool assignment — **not final eligible training counts**.*

| Policy change | Approx. raw rows affected | Pool / note |
|---------------|--------------------------:|-------------|
| **Nazario approved** (not recommended now) | ~1,565 | Would unblock dominant **REAL_PHISHING_POOL** historical positives (~1,552 canonical per NB02 balance report) |
| **Enron ham approved** (recommended) | ~15,791 | Would add **LEGITIMATE_POOL** workplace negatives (subset of ~29,424 canonical `enron_csv` rows) |
| **Enron spam** (unchanged) | ~13,976 | Remains blocked |
| **Already approved negatives** (broad audit) | CEAS ~39,154 + SpamAssassin ~5,809 + Ling ~2,859 | Sufficient without Enron ham |

Re-applying approved language policy in NB02 would require an **explicit authorized rerun** — not performed in this task.

---

## 15. Final Decision Table

| component | identity_confidence | language_decision | evidence_source | language_confidence | Corpus_v1_recommendation | remaining_risk |
|-----------|--------------------:|-------------------|-----------------|---------------------|----------------------------|----------------|
| **Nazario (all rows)** | MEDIUM | **INSUFFICIENT** | UNKNOWN (retain) | unknown | **Exclude from English Tier B**; keep `REVIEW_REQUIRED` / `und` | Primary positives blocked; multilingual tail documented + observed |
| **Enron ham (`label=0`)** | MEDIUM | **APPROVE** | SOURCE_LEVEL_DOCUMENTATION | SOURCE_LEVEL | **Include in English Tier B negatives** (optional for diversity) | Residual non-English workplace mail possible but no material contradiction |
| **Enron spam (`label=1`)** | LOW–MEDIUM | **NOT APPROVED (unchanged)** | UNKNOWN | unknown | **Exclude** from English Corpus v1 | Spam provenance unresolved; possible multilingual spam |

---

## 16. Sources

| Source title | Author / organization | Year | URL | Type | Claim supported | Evidence strength |
|--------------|----------------------|------|-----|------|-----------------|-------------------|
| Nazario Phishing Corpus README | José Nazario | 2005+ (README updated 2026) | https://monkey.org/~jose/phishing/README.txt | Author documentation | Personal hand-classified phishing inbox; **no language scope** | **PRIMARY_STRONG** |
| Nazario Phishing Corpus archive index | José Nazario | 2005–2026 | https://monkey.org/~jose/phishing/ | Author hosting | mbox archive structure and scale | **PRIMARY_STRONG** |
| Using Syntactic Features for Phishing Detection | Gilchan Park; Julia M. Taylor | 2015 | https://arxiv.org/abs/1506.00037 | Academic paper | Nazario corpus contains **non-English emails** removed during preprocessing | **PRIMARY_STRONG** (re Nazario multilingual content) |
| MeAJOR: Merged email Assets from Joint Open-source Repositories | GECAD / ISEP | 2025 | https://pmc.ncbi.nlm.nih.gov/articles/PMC13080633/ | Research dataset paper | Nazario from author inbox; Michigan, USA; dataset scale | **PRIMARY_INDIRECT** (provenance/geography, not language) |
| MeAJOR Corpus (arXiv) | GECAD / ISEP | 2025 | https://arxiv.org/html/2507.17978v2 | Research paper | Multi-source corpus table incl. Nazario 11,527 | **SECONDARY_STRONG** (scale/lineage) |
| Phish Email Datasets (Nazario.parquet) | puyang2025 | 2024+ | https://huggingface.co/datasets/puyang2025/phish-email-datasets | Repository dataset card | **1,565-row** export schema/count match | **SECONDARY_STRONG** (local identity linkage) |
| Seven Phishing/Spam Email Datasets | Jinqiang Ding et al. (HF mirrors) | 2024+ | https://huggingface.co/datasets/puyang2025/seven-phishing-email-datasets | Repository dataset card | **Enron partition 29,767** exact counts | **SECONDARY_STRONG** (Enron CSV identity) |
| Enron Email Dataset | CALO / CMU (William W. Cohen) | 2015 version cited | https://www.cs.cmu.edu/~enron/ | Authoritative corpus page | US Enron workplace email research corpus (~500k msgs) | **PRIMARY_STRONG** (workplace genre; not this CSV) |
| Enron Email Dataset (WAC) | WAC Clearinghouse | — | https://wacclearinghouse.org/jwa/corpora/enron/ | Corpus description | 1998–2002 US workplace Enron communication | **SECONDARY_STRONG** |
| Spam Filtering with Naive Bayes — Which Naive Bayes? | Metsis; Androutsopoulos; Paliouras | 2006 | https://nes.aueb.gr/ipl/nlp/pubs/ceas2006_paper.pdf | Academic paper | Enron-Spam ham from Enron users; **spam from external sources** | **PRIMARY_STRONG** (Enron-Spam corpus, not verified for local CSV spam) |
| Language Provenance Audit (broad) | This project | 2026-07-25 | `reports/email_preprocessing/language_provenance_audit.md` | Internal audit | Baseline decisions for other sources | **PRIMARY** (local policy context) |
| Email Dataset Study (Notebook 01 artefacts) | This project | 2026 | `reports/email_dataset_study/` | Internal registry | Schemas, counts, SHA-256, `enron_representation_mismatch` | **PRIMARY** (local) |

**Not used as primary evidence:** Kaggle descriptions, GitHub tutorial READMEs, “looks English” sampling, ASCII/Latin ratios, or automatic language detection.

---

## 17. Files Created

| File | Purpose |
|------|---------|
| `reports/email_preprocessing/nazario_enron_ham_language_audit.md` | This targeted audit report |

---

## 18. Files Modified

**None.**

### Safety confirmation

- Notebook 01 (**`notebooks/emails/01_dataset_study.ipynb`**) — **untouched**
- Notebook 02 (**`notebooks/emails/02_preprocessing.ipynb`**) — **untouched**
- Raw datasets under `datasets/raw/emails/` — **untouched**
- PhishFuzzer audit manifest — **untouched**
- Working manifests — **untouched**
- Eligibility statuses — **unchanged**
- Corpus Candidate v1 — **not created/frozen**
- **No language detector used**
- **No packages installed**
- **No deduplication rerun**
- **No balancing, splitting, feature engineering, or training**
- URL pipeline — **untouched**

---

*End of targeted audit.*
