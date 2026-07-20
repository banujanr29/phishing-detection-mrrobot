"""Build notebooks/urls/03_eda.ipynb — Exploratory Data Analysis (URL modality)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "urls" / "03_eda.ipynb"

nb = new_notebook()
cells: list = []


def md(src: str) -> None:
    cells.append(new_markdown_cell(src.strip("\n") + "\n"))


def code(src: str) -> None:
    cells.append(new_code_cell(src.strip("\n") + "\n"))


md("""
# Exploratory Data Analysis: URL Phishing Detection Pipeline

This notebook constitutes the **Exploratory Data Analysis (EDA)** phase of the *Adaptive Phishing Detection Framework* (Intelligent Phishing Website Detection Using Machine Learning with Adaptive Learning). It follows completed Dataset Study (`01_dataset_study.ipynb`) and Preprocessing (`02_preprocessing.ipynb`).

## Scope

| Artefact | Path | Role |
|----------|------|------|
| Master dataset (read-only) | `datasets/processed/urls/url_dataset_processed.csv` | Sole analysis input |
| Feature Catalog (design) | `docs/research/feature_catalog.md` | Candidate features under empirical review |
| Master identity record | `docs/research/master_dataset.md` | Dataset version / limitations |

## Methodological constraints

1. The master CSV is opened **read-only** and is never overwritten.
2. Exploratory lexical/structural metrics are computed **in memory only** for analysis; they do **not** constitute the final feature matrix.
3. No balancing, oversampling, undersampling, SMOTE, feature selection, SHAP, or model training is performed.
4. **Full-dataset** statistics underpin all conclusions; dense plots may use a reproducible random sample (documented when used).
5. Every analysis answers a research question (RQ1–RQ10) with interpretation for Feature Engineering.
""")

md("""
## 1. Research Metadata

| Field | Value |
|-------|-------|
| Project Title | Intelligent Phishing Website Detection Using Machine Learning with Adaptive Learning |
| Framework name | Adaptive Phishing Detection Framework |
| Notebook Name | `03_eda.ipynb` |
| Version | `1.0.0` |
| Author | Banujan Ravishankar |
| Date | Generated automatically at runtime (UTC) |
| Status | Exploratory Data Analysis - URL modality |
| Upstream | `02_preprocessing.ipynb` (complete; master dataset approved) |
| Downstream | `04_feature_engineering.ipynb` |
""")

md("""
## 2. Objectives

1. Characterise the processed master dataset (scale, schema, missingness, provenance).
2. Quantify class and source distributions and discuss imbalance implications **without** resampling.
3. Compare phishing and legitimate identifiers lexically and structurally using temporary exploratory metrics.
4. Assess whether phishing-related keywords and URL entropy show empirical class separation.
5. Analyse metadata for research insight only (not as predictive recommendations).
6. Map EDA evidence back to the Feature Catalog and recommend Approve / Evaluate / Reject for Notebook 04.
7. Document biases, limitations, and threats to validity at dissertation quality.
""")

md("""
## 3. Research Questions

| ID | Research question |
|----|-------------------|
| RQ1 | What are the characteristics of the processed dataset? |
| RQ2 | How are phishing and legitimate URLs distributed? |
| RQ3 | Do phishing URLs differ lexically from legitimate URLs (URL length)? |
| RQ4 | What structural differences exist between phishing and legitimate URLs? |
| RQ5 | Are phishing-related keywords genuinely discriminative? |
| RQ6 | Does URL entropy appear useful? |
| RQ7 | What insights can metadata provide? |
| RQ8 | Which candidate features are supported by the data? |
| RQ9 | What biases and limitations exist? |
| RQ10 | Which features should proceed to Feature Engineering? |
""")

md("""
## 4. Overview

```text
Master CSV (read-only)
        |
        +-- Integrity verification
        +-- RQ1-RQ2  Dataset & class characterisation
        +-- Temporary exploratory metrics (in-memory only)
        +-- RQ3-RQ6  Lexical / structural / keyword / entropy evidence
        +-- RQ7      Metadata (research-only)
        +-- RQ8-RQ10 Catalog validation & FE recommendations
        +-- Figures -> reports/eda/
```

**Why temporary metrics?** EDA must probe candidate signals without committing to a production feature matrix. Implementation belongs to Notebook 04 after Approve decisions.
""")

md("""
## 5. Import Libraries

Analyses use **pandas** / **numpy** for tabular computation, **matplotlib** / **seaborn** for publication figures, and **scipy.stats** for non-parametric tests and effect sizes. Logging is preferred over informal printing.
""")

code("""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("eda_urls")

pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 120)
pd.set_option("display.max_rows", 60)
sns.set_theme(style="whitegrid", context="notebook")

logger.info("Libraries loaded successfully.")
""")

md("""
## 6. Configuration

Paths resolve via `pathlib` relative to the repository root. Figures and EDA summary tables are written under `reports/eda/`. The master CSV is never modified.
""")

code("""
PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "urls":
    PROJECT_ROOT = PROJECT_ROOT.parents[1]
elif (PROJECT_ROOT / "datasets").exists() is False:
    for candidate in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (candidate / "datasets" / "processed" / "urls").exists():
            PROJECT_ROOT = candidate
            break

MASTER_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "urls" / "url_dataset_processed.csv"
)
CATALOG_PATH = PROJECT_ROOT / "docs" / "research" / "feature_catalog.md"
REPORT_DIR = PROJECT_ROOT / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
PLOT_SAMPLE_N = 15000
NOTEBOOK_NAME = "03_eda.ipynb"
NOTEBOOK_VERSION = "1.0.0"
PROJECT_TITLE = (
    "Intelligent Phishing Website Detection Using Machine Learning "
    "with Adaptive Learning"
)
AUTHOR = "Banujan Ravishankar"
NOTEBOOK_STATUS = "Exploratory Data Analysis - Complete (URL modality)"

EXPECTED_COLUMNS = [
    "url",
    "label",
    "source",
    "submission_time",
    "verification_time",
    "target",
    "verified",
    "online",
    "rank",
]

KEYWORDS = [
    "login",
    "secure",
    "verify",
    "account",
    "update",
    "bank",
    "password",
    "signin",
    "confirm",
]

assert MASTER_PATH.is_file(), f"Missing master dataset: {MASTER_PATH}"
assert CATALOG_PATH.is_file(), f"Missing feature catalog: {CATALOG_PATH}"

logger.info("PROJECT_ROOT = %s", PROJECT_ROOT)
logger.info("Master path = %s", MASTER_PATH)
logger.info("Report directory = %s", REPORT_DIR)
""")

code(
    """
ANALYSIS_DATE_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
research_metadata = pd.DataFrame(
    [
        {"field": "Project Title", "value": PROJECT_TITLE},
        {"field": "Notebook Name", "value": NOTEBOOK_NAME},
        {"field": "Version", "value": NOTEBOOK_VERSION},
        {"field": "Author", "value": AUTHOR},
        {"field": "Date", "value": ANALYSIS_DATE_UTC},
        {"field": "Status", "value": NOTEBOOK_STATUS},
        {"field": "Phase", "value": "Exploratory Data Analysis"},
        {
            "field": "Master dataset",
            "value": str(MASTER_PATH.relative_to(PROJECT_ROOT)),
        },
        {
            "field": "Feature catalog",
            "value": str(CATALOG_PATH.relative_to(PROJECT_ROOT)),
        },
        {"field": "Plot sample size", "value": PLOT_SAMPLE_N},
        {"field": "Random seed", "value": RANDOM_SEED},
    ]
)
display(Markdown("**Research metadata**"))
display(research_metadata)
"""
)

md(
    """
## 7. Helper Functions

Helpers encapsulate loading, temporary exploratory metric computation, descriptive statistics, hypothesis tests with effect sizes, plotting, and figure export. Exploratory metrics are **analysis-only** and are not persisted as a feature matrix.
"""
)

# Helpers cell: use """ outer; docstrings inside use '''
code("""
def file_size_mb(path: Path) -> float:
    '''Return file size in mebibytes.'''
    return path.stat().st_size / (1024 * 1024)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    '''Compute SHA-256 hex digest of a file.'''
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def display_df(df: pd.DataFrame, title: str | None = None) -> None:
    '''Display an optional title and DataFrame.'''
    if title:
        display(Markdown(f"**{title}**"))
    display(df)


def ensure_scheme_for_parsing(value: Any, default_scheme: str = "http") -> str:
    '''Temporarily prepend a scheme for parsers; does not mutate stored data.'''
    text = str(value).strip()
    if not text:
        return text
    parsed = urlparse(text)
    if parsed.scheme:
        return text
    return f"{default_scheme}://{text}"


def shannon_entropy(text: str) -> float:
    '''Shannon entropy (bits) of character distribution in a string.'''
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def describe_by_label(series: pd.Series, labels: pd.Series) -> pd.DataFrame:
    '''Full-data descriptive statistics by binary label.'''
    rows: list[dict[str, Any]] = []
    for lab, name in [(1, "phishing"), (0, "legitimate")]:
        s = series.loc[labels == lab].dropna().astype(float)
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        rows.append(
            {
                "class": name,
                "label": lab,
                "n": int(s.shape[0]),
                "mean": float(s.mean()),
                "median": float(s.median()),
                "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                "iqr": float(q3 - q1),
                "min": float(s.min()) if len(s) else np.nan,
                "max": float(s.max()) if len(s) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    '''Cliff delta effect size via rank-biserial from Mann-Whitney U.'''
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return float("nan")
    u_stat, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(1.0 - (2.0 * u_stat) / (n1 * n2))


def interpret_cliffs_delta(delta: float) -> str:
    '''Interpret absolute Cliff delta magnitude (Romano et al.).'''
    a = abs(delta)
    if np.isnan(a):
        return "undefined"
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def mannwhitney_report(
    series: pd.Series,
    labels: pd.Series,
    feature_name: str,
) -> dict[str, Any]:
    '''Mann-Whitney U comparing label=1 vs label=0 with Cliff delta.'''
    x = series.loc[labels == 1].dropna().astype(float).to_numpy()
    y = series.loc[labels == 0].dropna().astype(float).to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    max_n = 50000
    if len(x) > max_n:
        x = rng.choice(x, size=max_n, replace=False)
    if len(y) > max_n:
        y = rng.choice(y, size=max_n, replace=False)
    u_stat, p_value = stats.mannwhitneyu(x, y, alternative="two-sided")
    delta = cliffs_delta(x, y)
    return {
        "feature": feature_name,
        "test": "Mann-Whitney U (two-sided)",
        "n_phish_test": int(len(x)),
        "n_legit_test": int(len(y)),
        "U": float(u_stat),
        "p_value": float(p_value),
        "cliffs_delta": float(delta),
        "effect_magnitude": interpret_cliffs_delta(delta),
        "note": (
            "Descriptives use the full dataset; MWU/effect size may use stratified "
            f"subsamples (cap {max_n:,}/class, seed={RANDOM_SEED}) for tractability."
        ),
    }


def chi_square_keyword(
    presence: pd.Series,
    labels: pd.Series,
    keyword: str,
) -> dict[str, Any]:
    '''Chi-square test of independence for keyword presence vs label.'''
    table = pd.crosstab(labels, presence.astype(int))
    table = table.reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = float(table.to_numpy().sum())
    cramers_v = math.sqrt(chi2 / n) if n else float("nan")
    return {
        "keyword": keyword,
        "test": "Chi-square independence",
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p),
        "cramers_v": float(cramers_v),
        "contingency": table.to_dict(),
    }


def save_fig(fig: plt.Figure, filename: str) -> Path:
    '''Save a matplotlib figure under REPORT_DIR.'''
    out = REPORT_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    logger.info("Saved figure -> %s", out.name)
    return out


def plot_label_hist(
    df_plot: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
    bins: int = 40,
) -> Path:
    '''Overlay histograms by label on a plot sample.'''
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lab, name, color in [
        (1, "phishing", "#BF616A"),
        (0, "legitimate", "#A3BE8C"),
    ]:
        vals = df_plot.loc[df_plot["label"] == lab, column].dropna()
        ax.hist(vals, bins=bins, alpha=0.55, label=name, color=color, density=True)
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    return save_fig(fig, filename)


def plot_label_box_violin(
    df_plot: pd.DataFrame,
    column: str,
    title_prefix: str,
    file_prefix: str,
) -> tuple[Path, Path]:
    '''Boxplot and violin plot by label (plot sample).'''
    fig1, ax1 = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(
        data=df_plot,
        x="label",
        y=column,
        hue="label",
        palette={0: "#A3BE8C", 1: "#BF616A"},
        legend=False,
        ax=ax1,
    )
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["legitimate (0)", "phishing (1)"])
    ax1.set_title(f"{title_prefix} - boxplot (sample n={len(df_plot):,})")
    fig1.tight_layout()
    p1 = save_fig(fig1, f"{file_prefix}_boxplot.png")

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    sns.violinplot(
        data=df_plot,
        x="label",
        y=column,
        hue="label",
        palette={0: "#A3BE8C", 1: "#BF616A"},
        cut=0,
        inner="quartile",
        legend=False,
        ax=ax2,
    )
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["legitimate (0)", "phishing (1)"])
    ax2.set_title(f"{title_prefix} - violin (sample n={len(df_plot):,})")
    fig2.tight_layout()
    p2 = save_fig(fig2, f"{file_prefix}_violin.png")
    return p1, p2


def compute_exploratory_metrics(urls: pd.Series) -> pd.DataFrame:
    '''Compute temporary exploratory lexical/structural metrics (in-memory).'''
    s = urls.astype("string").fillna("")
    url_length = s.str.len().astype("int64")
    num_dots = s.str.count(r"\\.").astype("int64")
    num_hyphens = s.str.count("-").astype("int64")
    num_underscores = s.str.count("_").astype("int64")
    num_digits = s.str.count(r"\\d").astype("int64")
    num_slashes = s.str.count("/").astype("int64")
    has_at = s.str.contains("@", regex=False).astype("int64")

    path_lengths: list[int] = []
    query_lengths: list[int] = []
    path_depths: list[int] = []
    param_counts: list[int] = []
    has_ip: list[int] = []
    is_https: list[int] = []
    domain_lengths: list[int] = []

    ip_re = re.compile(r"^(?:\\d{1,3}\\.){3}\\d{1,3}$|^\\[[0-9a-fA-F:]+\\]$")

    for raw in s.tolist():
        text_u = str(raw)
        has_scheme = "://" in text_u
        is_https.append(1 if text_u.lower().startswith("https://") else 0)
        parse_text = ensure_scheme_for_parsing(text_u)
        try:
            parsed = urlparse(parse_text)
        except Exception:
            path_lengths.append(0)
            query_lengths.append(0)
            path_depths.append(0)
            param_counts.append(0)
            has_ip.append(0)
            domain_lengths.append(0)
            continue
        path = parsed.path or ""
        query = parsed.query or ""
        if not has_scheme and parsed.path in {"", "/"} and not query:
            path_lengths.append(0)
            query_lengths.append(0)
            path_depths.append(0)
            param_counts.append(0)
        else:
            path_lengths.append(len(path))
            query_lengths.append(len(query))
            segments = [seg for seg in path.split("/") if seg]
            path_depths.append(len(segments))
            param_counts.append(len(parse_qs(query)) if query else 0)
        host = parsed.hostname or ""
        has_ip.append(1 if host and ip_re.match(host) else 0)
        domain_lengths.append(len(host))

    entropies = [shannon_entropy(str(u)) for u in s.tolist()]

    return pd.DataFrame(
        {
            "url_length": url_length.to_numpy(),
            "num_dots": num_dots.to_numpy(),
            "num_hyphens": num_hyphens.to_numpy(),
            "num_underscores": num_underscores.to_numpy(),
            "num_digits": num_digits.to_numpy(),
            "num_slashes": num_slashes.to_numpy(),
            "has_at_symbol": has_at.to_numpy(),
            "path_length": path_lengths,
            "query_length": query_lengths,
            "path_depth": path_depths,
            "num_params": param_counts,
            "has_ip_address": has_ip,
            "is_https_observed": is_https,
            "domain_length": domain_lengths,
            "url_entropy": entropies,
        }
    )


def keyword_presence_matrix(urls: pd.Series, keywords: list[str]) -> pd.DataFrame:
    '''Binary keyword presence on lowercased URL/domain strings.'''
    lower = urls.astype("string").fillna("").str.lower()
    data = {
        f"kw_{kw}": lower.str.contains(kw, regex=False).astype("int64")
        for kw in keywords
    }
    return pd.DataFrame(data)


def stratified_plot_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    '''Reproducible stratified sample by label for dense plots.'''
    parts = []
    rng = np.random.default_rng(seed)
    per_class = max(1, n // 2)
    for lab in [0, 1]:
        sub = df.loc[df["label"] == lab]
        take = min(per_class, len(sub))
        idx = rng.choice(sub.index.to_numpy(), size=take, replace=False)
        parts.append(df.loc[idx])
    out = pd.concat(parts, axis=0).sample(frac=1.0, random_state=seed)
    return out.reset_index(drop=True)


def rq_closing(findings: str, interpretation: str, impact: str) -> None:
    '''Render standard RQ closing blocks.'''
    display(
        Markdown(
            f"### Key Findings\\n\\n{findings}\\n\\n"
            f"### Research Interpretation\\n\\n{interpretation}\\n\\n"
            f"### Impact on Feature Engineering\\n\\n{impact}\\n"
        )
    )


logger.info("Helper functions defined.")
""")

print("PART1_OK")
