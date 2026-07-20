"""Append RQ sections and finalize notebooks/urls/03_eda.ipynb builder."""

from __future__ import annotations

from pathlib import Path

# This file is meant to be exec'd after the first part's functions (md/code/cells/nb/OUT)
# Or run as continuation by importing - instead we just append content via build.

PART2 = r'''
md(
    """
## Exploratory Metrics (Temporary, In-Memory)

The following lexical and structural quantities are computed solely to answer RQ3–RQ6. They are **not** exported as the final feature matrix and do **not** modify the master CSV.

**Important representation note.** PhishTank rows are full URLs; Tranco rows are bare domains (no scheme/path/query by construction after Notebook 02). Structural contrasts involving path/query therefore partly reflect representation differences and must be interpreted cautiously (see RQ9).
"""
)

code(
    """
logger.info("Computing temporary exploratory metrics on full dataset (%s rows)...", f"{len(df):,}")
metrics = compute_exploratory_metrics(df["url"])
kw_mat = keyword_presence_matrix(df["url"], KEYWORDS)
eda = pd.concat(
    [df[["url", "label", "source"]].reset_index(drop=True), metrics, kw_mat],
    axis=1,
)
logger.info("Exploratory frame ready: %s rows × %s columns", f"{len(eda):,}", eda.shape[1])

plot_df = stratified_plot_sample(eda, PLOT_SAMPLE_N, RANDOM_SEED)
logger.info(
    "Plot sample drawn: %s rows (stratified by label, seed=%s)",
    f"{len(plot_df):,}",
    RANDOM_SEED,
)
display_df(
    pd.DataFrame(
        [
            {
                "full_n": len(eda),
                "plot_sample_n": len(plot_df),
                "plot_phish": int((plot_df["label"] == 1).sum()),
                "plot_legit": int((plot_df["label"] == 0).sum()),
                "metric_columns": metrics.shape[1],
                "keyword_columns": kw_mat.shape[1],
            }
        ]
    ),
    "Exploratory computation summary",
)
"""
)

md(
    """
## RQ1 — Dataset Characteristics

**Question:** What are the characteristics of the processed dataset?

We summarise scale, schema, label/source composition, missingness, and metadata availability on the **full** master table.
"""
)

code(
    """
rq1_summary = pd.DataFrame(
    [
        {"metric": "n_records", "value": len(df)},
        {"metric": "n_columns", "value": df.shape[1]},
        {"metric": "phishing_label_1", "value": int((df["label"] == 1).sum())},
        {"metric": "legitimate_label_0", "value": int((df["label"] == 0).sum())},
        {"metric": "source_PhishTank", "value": int((df["source"] == "PhishTank").sum())},
        {"metric": "source_Tranco", "value": int((df["source"] == "Tranco").sum())},
        {"metric": "missing_cells_total", "value": int(df.isna().sum().sum())},
        {
            "metric": "submission_time_non_null",
            "value": int(df["submission_time"].notna().sum()),
        },
        {
            "metric": "verification_time_non_null",
            "value": int(df["verification_time"].notna().sum()),
        },
        {"metric": "target_non_null", "value": int(df["target"].notna().sum())},
        {"metric": "rank_non_null", "value": int(df["rank"].notna().sum())},
        {"metric": "sha256_prefix", "value": master_sha[:16]},
    ]
)
display_df(rq1_summary, "RQ1 — dataset characteristics (full data)")

missing_by_col = (
    df.isna()
    .mean()
    .mul(100)
    .round(4)
    .rename("missing_pct")
    .reset_index()
    .rename(columns={"index": "column"})
)
display_df(missing_by_col, "RQ1 — missingness by column (%)")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
src_counts = df["source"].value_counts()
axes[0].bar(src_counts.index.astype(str), src_counts.values, color=["#BF616A", "#5E81AC"])
axes[0].set_title("Source distribution (full data)")
axes[0].set_ylabel("Rows")
lab_counts = df["label"].value_counts().sort_index()
axes[1].bar(
    ["legitimate (0)", "phishing (1)"],
    [lab_counts.get(0, 0), lab_counts.get(1, 0)],
    color=["#A3BE8C", "#BF616A"],
)
axes[1].set_title("Label distribution (full data)")
fig.tight_layout()
save_fig(fig, "rq1_source_label_distribution.png")

rq_closing(
    findings=(
        f"The master table contains **{len(df):,}** rows and **{df.shape[1]}** columns. "
        f"Phishing rows equal PhishTank rows ({int((df['label']==1).sum()):,}); "
        f"legitimate rows equal Tranco rows ({int((df['label']==0).sum()):,}). "
        "Missingness is structural: timestamps/target/verified/online are absent for Tranco; "
        "rank is absent for PhishTank."
    ),
    interpretation=(
        "The processed corpus is a deliberately heterogeneous merge of a timestamped phishing "
        "URL feed and a popularity-ranked domain list. Column missingness is therefore "
        "**informative about provenance**, not random corruption."
    ),
    impact=(
        "Feature engineering must treat metadata as optional/source-conditional and must not "
        "impute fabricated timestamps or protocols for Tranco domains."
    ),
)
"""
)
