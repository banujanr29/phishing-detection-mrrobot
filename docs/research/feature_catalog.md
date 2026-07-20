# Feature Catalog: URL Phishing Detection

**Project:** Adaptive Phishing Detection Framework  
**Document type:** Design catalog (not an implementation artefact)  
**Version:** 1.0.0  
**Date:** 2026-07-20  
**Related notebook:** `notebooks/urls/02_preprocessing.ipynb`  
**Master dataset:** `datasets/processed/urls/url_dataset_processed.csv`

---

## 1. Purpose and Scope

This document catalogues **candidate handcrafted features** for the URL modality of the research project. It exists to:

1. Separate **feature design** from **feature extraction** (extraction occurs only in a later notebook).
2. Provide a dissertation-ready inventory with motivation and provenance for every proposed variable.
3. Prevent ad-hoc invention of features during modelling by requiring catalog status (`Candidate` / `Approved` / `Rejected`) before implementation.

**Out of scope for this document**

- Computing feature values on the master dataset
- Model training, hyperparameter search, or evaluation
- Using the UCI Phishing Websites dataset as training data

The [UCI Phishing Websites](https://archive.ics.uci.edu/ml/datasets/phishing+websites) resource is used **only as inspiration** for feature ideas. Training labels and instances come from the PhishTank + Tranco master dataset produced in Notebook 02.

---

## 2. Provenance Codes

| Code | Meaning |
|------|---------|
| **UCI Inspired** | Conceptually related to a UCI Phishing Websites attribute, re-specified for raw URL strings in this project |
| **Literature** | Commonly used in peer-reviewed phishing / URL classification literature |
| **Proposed** | Project-specific proposal motivated by adaptive learning goals or observed corpus properties |

---

## 3. Status Codes

| Status | Meaning |
|--------|---------|
| **Candidate** | Plausible; pending EDA / correlation / leakage review before implementation |
| **Approved** | Accepted for implementation in `04_feature_engineering.ipynb` (subject to final review) |
| **Rejected** | Explicitly excluded (e.g., requires live web fetches incompatible with offline reproducibility, or not computable from URL text alone without external APIs) |

> **Note:** Initial statuses below are conservative. Features that need external services (WHOIS age, page rank, DNS live queries, HTML DOM inspection) are marked **Rejected** for the *offline URL-text pipeline*, not because the idea is scientifically invalid. They may be revisited in a future host-based modality.

---

## 4. Implementation Constraints (Binding)

1. Features must be computable from the master row fields, primarily `url`, without mutating labels.
2. For **Tranco** rows, `url` is a **synthetic** form `http://{domain}/` (see Notebook 02 decision D08). Scheme-based features (e.g., HTTPS) must be interpreted as **source-aware** or restricted to PhishTank rows.
3. No feature may encode raw `source` or `label` directly as a predictive input (label leakage).
4. Temporal metadata (`submission_time`, `verification_time`) may support **evaluation protocols** and adaptive learning, but treating absolute timestamps as predictive features risks spurious correlation with collection windows; prefer derived temporal features only with explicit justification.
5. Approval does **not** imply final selection: Feature Analysis & Selection remains a later research phase.

---

## 5. Feature Inventory

### 5.1 Lexical Features

#### URL Length

| Field | Value |
|-------|-------|
| **Feature Name** | `url_length` |
| **Category** | Lexical |
| **Description** | Number of characters in the full URL string. |
| **Motivation** | Phishing URLs are frequently longer than legitimate landing URLs due to obfuscation, tracking tokens, and nested redirects. |
| **Source** | UCI Inspired (`URL_Length`) |
| **Status** | Candidate |

#### Number of Dots

| Field | Value |
|-------|-------|
| **Feature Name** | `num_dots` |
| **Category** | Lexical |
| **Description** | Count of `.` characters in the URL. |
| **Motivation** | Excessive dots often indicate deep subdomain chains used for brand impersonation. |
| **Source** | Literature |
| **Status** | Candidate |

#### Number of Digits

| Field | Value |
|-------|-------|
| **Feature Name** | `num_digits` |
| **Category** | Lexical |
| **Description** | Count of digit characters (`0–9`) in the URL. |
| **Motivation** | Digits appear in randomised hostnames, campaign IDs, and IP-like tokens. |
| **Source** | Literature |
| **Status** | Candidate |

#### Number of Hyphens

| Field | Value |
|-------|-------|
| **Feature Name** | `num_hyphens` |
| **Category** | Lexical |
| **Description** | Count of `-` characters in the URL. |
| **Motivation** | Hyphenated brand look-alikes (e.g., `pay-pal`) are a known phishing pattern (related to UCI `Prefix_Suffix`). |
| **Source** | UCI Inspired (`Prefix_Suffix`) |
| **Status** | Candidate |

#### Number of Underscores

| Field | Value |
|-------|-------|
| **Feature Name** | `num_underscores` |
| **Category** | Lexical |
| **Description** | Count of `_` characters in the URL. |
| **Motivation** | Underscores are uncommon in well-formed hostnames and may signal generated or non-standard paths. |
| **Source** | Literature |
| **Status** | Candidate |

#### Number of Subdomains

| Field | Value |
|-------|-------|
| **Feature Name** | `num_subdomains` |
| **Category** | Lexical |
| **Description** | Number of subdomain labels excluding the registrable domain (requires public-suffix-aware parsing). |
| **Motivation** | Deep subdomain nesting is associated with phishing hosting on compromised or free DNS providers (UCI `having_Sub_Domain`). |
| **Source** | UCI Inspired (`having_Sub_Domain`) |
| **Status** | Candidate |

#### HTTPS Indicator

| Field | Value |
|-------|-------|
| **Feature Name** | `is_https` |
| **Category** | Lexical |
| **Description** | Binary indicator that the URL scheme is `https`. |
| **Motivation** | Historically informative, though modern phishing widely uses TLS; still useful as a weak prior and for interaction terms. |
| **Source** | UCI Inspired (`SSLfinal_State` / `HTTPS_token`) |
| **Status** | Candidate |

> **Caveat:** Always `False` for synthetic Tranco URLs under current preprocessing. Prefer conditioning on `source` during analysis or excluding this feature for Tranco rows.

#### IP Address in URL

| Field | Value |
|-------|-------|
| **Feature Name** | `has_ip_address` |
| **Category** | Lexical |
| **Description** | Binary indicator that the host is an IPv4/IPv6 literal rather than a domain name. |
| **Motivation** | Direct-IP hosts bypass brand-domain expectations (UCI `having_IP_Address`). |
| **Source** | UCI Inspired (`having_IP_Address`) |
| **Status** | Candidate |

#### At Symbol Present

| Field | Value |
|-------|-------|
| **Feature Name** | `has_at_symbol` |
| **Category** | Lexical |
| **Description** | Binary indicator for `@` in the URL. |
| **Motivation** | The `@` token can obscure the true host in some user agents (UCI `having_At_Symbol`). |
| **Source** | UCI Inspired (`having_At_Symbol`) |
| **Status** | Candidate |

#### Double Slash Redirecting

| Field | Value |
|-------|-------|
| **Feature Name** | `has_double_slash_redirect` |
| **Category** | Lexical |
| **Description** | Indicator of `//` appearing beyond the scheme delimiter. |
| **Motivation** | Path-embedded `//` patterns are associated with redirect obfuscation (UCI `double_slash_redirecting`). |
| **Source** | UCI Inspired (`double_slash_redirecting`) |
| **Status** | Candidate |

#### Shortening Service

| Field | Value |
|-------|-------|
| **Feature Name** | `is_shortened` |
| **Category** | Lexical |
| **Description** | Binary indicator that the host matches a known URL shortener list. |
| **Motivation** | Shorteners hide the final landing page (UCI `Shortining_Service`). |
| **Source** | UCI Inspired (`Shortining_Service`) |
| **Status** | Candidate |

#### Special Character Count

| Field | Value |
|-------|-------|
| **Feature Name** | `num_special_chars` |
| **Category** | Lexical |
| **Description** | Count of non-alphanumeric characters excluding common URL delimiters as defined at implementation time. |
| **Motivation** | Elevated special-character density can indicate obfuscation or encoding abuse. |
| **Source** | Literature |
| **Status** | Candidate |

#### URL Entropy

| Field | Value |
|-------|-------|
| **Feature Name** | `url_entropy` |
| **Category** | Lexical |
| **Description** | Shannon entropy of character distribution over the full URL. |
| **Motivation** | Randomised phishing tokens and DGA-like hostnames tend toward higher entropy. |
| **Source** | Literature |
| **Status** | Candidate |

---

### 5.2 Domain Features

#### Top-Level Domain (TLD)

| Field | Value |
|-------|-------|
| **Feature Name** | `tld` |
| **Category** | Domain |
| **Description** | Public suffix / TLD extracted via a public-suffix-aware parser (e.g., `tldextract`). |
| **Motivation** | Certain TLDs are disproportionately abused for phishing campaigns. |
| **Source** | Literature |
| **Status** | Candidate |

#### Domain Length

| Field | Value |
|-------|-------|
| **Feature Name** | `domain_length` |
| **Category** | Domain |
| **Description** | Character length of the registrable domain (or full host, if explicitly defined). |
| **Motivation** | Abnormally long domains often concatenate brand tokens with noise. |
| **Source** | Literature |
| **Status** | Candidate |

#### Suspicious TLD

| Field | Value |
|-------|-------|
| **Feature Name** | `is_suspicious_tld` |
| **Category** | Domain |
| **Description** | Binary membership of the TLD in a curated high-abuse list (list versioned in-repo). |
| **Motivation** | Encodes prior knowledge of TLD abuse without requiring live reputation APIs. |
| **Source** | Proposed |
| **Status** | Candidate |

#### Domain Token Count

| Field | Value |
|-------|-------|
| **Feature Name** | `domain_token_count` |
| **Category** | Domain |
| **Description** | Number of labels in the host (split on `.`). |
| **Motivation** | Complements subdomain count with a simpler, parser-light alternative. |
| **Source** | Literature |
| **Status** | Candidate |

#### HTTPS Token in Domain

| Field | Value |
|-------|-------|
| **Feature Name** | `has_https_token_in_domain` |
| **Category** | Domain |
| **Description** | Indicator that the host/path contains the literal token `https` used deceptively. |
| **Motivation** | Attackers embed security cues in domain labels (UCI `HTTPS_token`). |
| **Source** | UCI Inspired (`HTTPS_token`) |
| **Status** | Candidate |

---

### 5.3 Path Features

#### Path Length

| Field | Value |
|-------|-------|
| **Feature Name** | `path_length` |
| **Category** | Path |
| **Description** | Character length of the URL path component. |
| **Motivation** | Phishing pages often nest long directory structures or hashed path segments. |
| **Source** | Literature |
| **Status** | Candidate |

#### Query Length

| Field | Value |
|-------|-------|
| **Feature Name** | `query_length` |
| **Category** | Path |
| **Description** | Character length of the query string. |
| **Motivation** | Long query strings may carry encoded payloads or tracking parameters atypical of simple benign homepages. |
| **Source** | Literature |
| **Status** | Candidate |

#### Parameter Count

| Field | Value |
|-------|-------|
| **Feature Name** | `num_params` |
| **Category** | Path |
| **Description** | Number of key-value pairs in the query string. |
| **Motivation** | Differentiates complex application URLs from apex-domain benign entries. |
| **Source** | Literature |
| **Status** | Candidate |

#### Path Depth

| Field | Value |
|-------|-------|
| **Feature Name** | `path_depth` |
| **Category** | Path |
| **Description** | Number of non-empty path segments. |
| **Motivation** | Deep paths can signal cloned site trees or phishing kits. |
| **Source** | Literature |
| **Status** | Candidate |

#### Fragment Present

| Field | Value |
|-------|-------|
| **Feature Name** | `has_fragment` |
| **Category** | Path |
| **Description** | Binary indicator of a non-empty URL fragment (`#...`). |
| **Motivation** | Fragments are sometimes used in client-side phishing routers. |
| **Source** | Proposed |
| **Status** | Candidate |

---

### 5.4 Keyword Features

Binary (or count) indicators for security- and finance-related tokens commonly used in phishing lures. Matching should be case-insensitive and applied to the full URL (host + path + query), with the matching policy frozen before training.

#### Login Keyword

| Field | Value |
|-------|-------|
| **Feature Name** | `kw_login` |
| **Category** | Keyword |
| **Description** | Presence of the token `login`. |
| **Motivation** | Credential-harvesting pages advertise login flows. |
| **Source** | Literature |
| **Status** | Candidate |

#### Verify Keyword

| Field | Value |
|-------|-------|
| **Feature Name** | `kw_verify` |
| **Category** | Keyword |
| **Description** | Presence of the token `verify`. |
| **Motivation** | Urgency / account-verification lures. |
| **Source** | Literature |
| **Status** | Candidate |

#### Secure Keyword

| Field | Value |
|-------|-------|
| **Feature Name** | `kw_secure` |
| **Category** | Keyword |
| **Description** | Presence of the token `secure`. |
| **Motivation** | False security signalling in phishing URLs. |
| **Source** | Literature |
| **Status** | Candidate |

#### Account Keyword

| Field | Value |
|-------|-------|
| **Feature Name** | `kw_account` |
| **Category** | Keyword |
| **Description** | Presence of the token `account`. |
| **Motivation** | Account-centric social engineering. |
| **Source** | Literature |
| **Status** | Candidate |

#### Update Keyword

| Field | Value |
|-------|-------|
| **Feature Name** | `kw_update` |
| **Category** | Keyword |
| **Description** | Presence of the token `update`. |
| **Motivation** | “Update your details” phishing narratives. |
| **Source** | Literature |
| **Status** | Candidate |

#### Bank Keyword

| Field | Value |
|-------|-------|
| **Feature Name** | `kw_bank` |
| **Category** | Keyword |
| **Description** | Presence of the token `bank`. |
| **Motivation** | Financial brand impersonation. |
| **Source** | Literature |
| **Status** | Candidate |

#### Password Keyword

| Field | Value |
|-------|-------|
| **Feature Name** | `kw_password` |
| **Category** | Keyword |
| **Description** | Presence of the token `password`. |
| **Motivation** | Direct credential-reset phishing cues. |
| **Source** | Literature |
| **Status** | Candidate |

#### Keyword Density

| Field | Value |
|-------|-------|
| **Feature Name** | `keyword_hit_count` |
| **Category** | Keyword |
| **Description** | Count of matched lure keywords from the curated lexicon above. |
| **Motivation** | Aggregates weak individual indicators into a single intensity signal. |
| **Source** | Proposed |
| **Status** | Candidate |

---

### 5.5 Statistical Features

#### Character Entropy (Host)

| Field | Value |
|-------|-------|
| **Feature Name** | `host_entropy` |
| **Category** | Statistical |
| **Description** | Shannon entropy computed on the host component only. |
| **Motivation** | Isolates randomness in hostnames from path/query noise. |
| **Source** | Literature |
| **Status** | Candidate |

#### Digit Ratio

| Field | Value |
|-------|-------|
| **Feature Name** | `digit_ratio` |
| **Category** | Statistical |
| **Description** | `num_digits / url_length` (safe division). |
| **Motivation** | Normalises digit usage by URL size for comparable scales. |
| **Source** | Literature |
| **Status** | Candidate |

#### Alphabet Ratio

| Field | Value |
|-------|-------|
| **Feature Name** | `alpha_ratio` |
| **Category** | Statistical |
| **Description** | Proportion of alphabetic characters in the URL. |
| **Motivation** | Complements digit ratio; low alpha ratios may indicate encoding-heavy URLs. |
| **Source** | Literature |
| **Status** | Candidate |

#### Vowel–Consonant Ratio (Host)

| Field | Value |
|-------|-------|
| **Feature Name** | `vowel_consonant_ratio` |
| **Category** | Statistical |
| **Description** | Ratio of vowels to consonants in the host alphanumeric characters. |
| **Motivation** | Extreme ratios can correlate with generated or non-linguistic hostnames. |
| **Source** | Proposed |
| **Status** | Candidate |

#### Character Continuity Rate

| Field | Value |
|-------|-------|
| **Feature Name** | `char_continuity_rate` |
| **Category** | Statistical |
| **Description** | Longest run of identical characters divided by URL length. |
| **Motivation** | Padding and repeated separators sometimes appear in obfuscated phishing URLs. |
| **Source** | Proposed |
| **Status** | Candidate |

---

### 5.6 Host / Network Features (External Dependency)

These UCI-inspired ideas are catalogued for completeness but **rejected for the offline URL pipeline** because they require live network, WHOIS, HTML, or third-party reputation services that harm reproducibility.

| Feature Name | Category | Description | Motivation | Source | Status |
|--------------|----------|-------------|------------|--------|--------|
| `domain_registration_length` | Host | Registration duration from WHOIS | Age/tenure priors (UCI) | UCI Inspired | Rejected |
| `age_of_domain` | Host | Domain age from WHOIS | Young domains over-represent phishing | UCI Inspired | Rejected |
| `dns_record_present` | Host | DNS resolution success | Missing DNS may indicate takedown/noise | UCI Inspired | Rejected |
| `web_traffic_proxy` | Host | External traffic rank | Popularity prior beyond Tranco | UCI Inspired | Rejected |
| `page_rank_proxy` | Host | External authority score | Graph authority signal | UCI Inspired | Rejected |
| `google_index` | Host | Search-index membership | Indexed vs ephemeral phishing hosts | UCI Inspired | Rejected |
| `favicon_brand_match` | Content | Favicon consistency checks | Brand spoofing detection | UCI Inspired | Rejected |
| `iframe_present` | Content | HTML iframe usage | Hidden framing attacks | UCI Inspired | Rejected |
| `right_click_disabled` | Content | Scripted UI restrictions | Anti-inspection behaviour | UCI Inspired | Rejected |

**Rationale for rejection (pipeline-level):** The present research stage constructs features from archived URL strings to guarantee offline, deterministic, dissertation-reproducible experiments. Host/content features remain valid future work under a separate modality with versioned external snapshots.

---

### 5.7 Metadata Features (Non-Predictive / Protocol Use)

These fields exist in the master dataset. They are **not** proposed as raw model inputs without careful protocol design.

| Feature Name | Category | Description | Motivation | Source | Status |
|--------------|----------|-------------|------------|--------|--------|
| `submission_time` | Metadata | PhishTank submission timestamp | Chronological splits / adaptive learning | Proposed | Candidate |
| `verification_latency_hours` | Metadata | `verification_time - submission_time` in hours | Data-quality / process feature; weak predictive use | Proposed | Candidate |
| `tranco_rank` | Metadata | Popularity rank for Tranco rows | Sampling weights / benign prior; missing for PhishTank | Proposed | Candidate |
| `phish_target_brand` | Metadata | PhishTank `target` brand string | Stratified evaluation; high cardinality risk if used raw | Proposed | Candidate |

---

## 6. Summary Counts

| Category | Candidate | Approved | Rejected |
|----------|-----------|----------|----------|
| Lexical | 13 | 0 | 0 |
| Domain | 5 | 0 | 0 |
| Path | 5 | 0 | 0 |
| Keyword | 8 | 0 | 0 |
| Statistical | 5 | 0 | 0 |
| Host / Content (external) | 0 | 0 | 9 |
| Metadata (protocol) | 4 | 0 | 0 |
| **Total** | **40** | **0** | **9** |

No features are marked **Approved** yet. Approval is reserved for the Feature Analysis & Selection phase after EDA on the master dataset.

---

## 7. Recommended Review Workflow

1. Complete EDA (`03_eda.ipynb`) on `url_dataset_processed.csv`.
2. Promote a minimal **Approved** subset (prefer lexical + path + keyword first; they are offline-computable).
3. Implement only Approved features in `04_feature_engineering.ipynb`.
4. Revisit Rejected host/content features only if the project expands to a reproducible external-feature store.
5. Update this catalog’s Version field whenever statuses change.

---

## 8. References (Indicative)

- Mohammad, R. M., Thabtah, F., & McCluskey, L. — UCI Phishing Websites dataset attribute definitions.
- PhishTank — verified phishing URL reports (positive class source).
- Tranco — research-oriented domain popularity ranking (benign prior).
- Survey literature on lexical URL phishing features (dots, entropy, shorteners, brand keywords).

---

**Document status:** Design complete for Notebook 02 deliverable. No feature values have been extracted.
