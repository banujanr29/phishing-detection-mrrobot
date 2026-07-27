"""Read-only exploratory data analysis for frozen Email Corpus v1 partitions."""

from __future__ import annotations

import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from email_pipeline.experiments.exp04_training_ratio import (
    EXPECTED_CORPUS_SHA256,
    EXPECTED_TEST_SHA256,
    EXPECTED_TRAIN_SHA256,
    EXPECTED_VALIDATION_SHA256,
    TRAIN_NEGATIVE,
    TRAIN_POSITIVE,
    TRAIN_TOTAL,
    VALIDATION_NEGATIVE,
    VALIDATION_POSITIVE,
    VALIDATION_TOTAL,
    verify_frozen_inputs,
)
from email_pipeline.preprocessing import sha256_file

EDA_VERSION = "email_eda_v1"
REPORT_DIR_REL = "reports/email_eda"
FIGURES_DIR_REL = f"{REPORT_DIR_REL}/figures"

CORPUS_REL = "datasets/processed/emails/email_corpus_v1.csv"
TRAIN_REL = "datasets/processed/emails/splits/email_corpus_v1_train.csv"
VALIDATION_REL = "datasets/processed/emails/splits/email_corpus_v1_validation.csv"
TEST_REL = "datasets/processed/emails/splits/email_corpus_v1_test.csv"
EXP04_COMPOSITION_REL = (
    "reports/email_training/experiments/exp04_training_ratio/ratio_sampling_composition.csv"
)

BINARY_PHISHING = "PHISHING"
BINARY_NON_PHISHING = "NON_PHISHING"

URL_PATTERN = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
HTML_PATTERNS: dict[str, re.Pattern[str]] = {
    "html_like": re.compile(r"(?i)<\s*html\b"),
    "anchor_tag": re.compile(r"(?i)<\s*a\b"),
    "form_tag": re.compile(r"(?i)<\s*form\b"),
    "image_tag": re.compile(r"(?i)<\s*img\b"),
    "script_tag": re.compile(r"(?i)<\s*script\b"),
    "style_tag": re.compile(r"(?i)<\s*style\b"),
    "any_tag": re.compile(r"(?i)<\s*[a-z][^>]*>"),
}

EDA_VECTORIZER_CONFIG: dict[str, Any] = {
    "lowercase": True,
    "ngram_range": (1, 1),
    "min_df": 5,
    "max_features": 10000,
    "strip_accents": "unicode",
}


class EdaError(Exception):
    """Raised when EDA frozen-input verification or invariants fail."""


def _analysis_class(row: pd.Series) -> str:
    if row["binary_label"] == BINARY_PHISHING:
        return "PHISHING"
    subtype = str(row.get("negative_subtype", "") or "").upper()
    return subtype if subtype in {"HAM", "SPAM"} else "NON_PHISHING_OTHER"


def prepare_text_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["subject"] = out["subject_original"].fillna("").astype(str)
    out["body"] = out["body_original"].fillna("").astype(str)
    out["combined_text"] = out["subject"] + "\n" + out["body"]
    out["analysis_class"] = out.apply(_analysis_class, axis=1)
    out["subject_chars"] = out["subject"].str.len()
    out["body_chars"] = out["body"].str.len()
    out["combined_chars"] = out["combined_text"].str.len()
    out["subject_words"] = out["subject"].str.split().map(len)
    out["body_words"] = out["body"].str.split().map(len)
    out["combined_words"] = out["combined_text"].str.split().map(len)
    out["subject_missing"] = out["subject"].str.strip().eq("")
    out["body_missing"] = out["body"].str.strip().eq("")
    out["combined_missing"] = out["combined_text"].str.strip().eq("")
    return out


def load_train_validation(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(project_root / TRAIN_REL, low_memory=False)
    validation = pd.read_csv(project_root / VALIDATION_REL, low_memory=False)
    return prepare_text_frame(train), prepare_text_frame(validation)


def verify_test_metadata_only(project_root: Path) -> dict[str, Any]:
    test_path = project_root / TEST_REL
    if not test_path.exists():
        raise EdaError(f"Missing frozen TEST artifact: {test_path}")
    test_sha = sha256_file(test_path)
    if test_sha != EXPECTED_TEST_SHA256:
        raise EdaError(f"TEST SHA mismatch: {test_sha}")
    manifest = json.loads(
        (project_root / "datasets/processed/emails/email_corpus_v1_partition_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    test_counts = manifest["class_counts_by_partition"]["TEST"]
    return {
        "test_path": TEST_REL,
        "test_sha256": test_sha,
        "test_content_loaded": False,
        "test_record_count": manifest["actual_counts"]["test"],
        "test_phishing": test_counts["PHISHING"],
        "test_non_phishing": test_counts["NON_PHISHING"],
    }


def class_composition_table(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for partition_name, df in [("TRAIN", train), ("VALIDATION", validation)]:
        total = len(df)
        for label in [BINARY_PHISHING, BINARY_NON_PHISHING]:
            sub = df[df["binary_label"] == label]
            rows.append(
                {
                    "partition": partition_name,
                    "metric": "binary_class",
                    "category": label,
                    "count": int(len(sub)),
                    "pct_of_partition": round(len(sub) / total, 6),
                }
            )
        for cls in ["PHISHING", "HAM", "SPAM"]:
            sub = df[df["analysis_class"] == cls]
            rows.append(
                {
                    "partition": partition_name,
                    "metric": "analysis_class",
                    "category": cls,
                    "count": int(len(sub)),
                    "pct_of_partition": round(len(sub) / total, 6),
                }
            )
        pos = df[df["binary_label"] == BINARY_PHISHING]
        for pool, cnt in pos["positive_pool"].fillna("UNKNOWN").value_counts().items():
            rows.append(
                {
                    "partition": partition_name,
                    "metric": "positive_pool",
                    "category": str(pool),
                    "count": int(cnt),
                    "pct_of_positives": round(cnt / len(pos), 6) if len(pos) else None,
                }
            )
    return pd.DataFrame(rows)


def source_composition_table(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total = len(df)
    for source, sub in df.groupby("source_dataset"):
        rows.append(
            {
                "partition": partition,
                "source_dataset": source,
                "total_count": int(len(sub)),
                "pct_of_partition": round(len(sub) / total, 6),
                "phishing_count": int((sub["binary_label"] == BINARY_PHISHING).sum()),
                "non_phishing_count": int((sub["binary_label"] == BINARY_NON_PHISHING).sum()),
                "ham_count": int((sub["analysis_class"] == "HAM").sum()),
                "spam_count": int((sub["analysis_class"] == "SPAM").sum()),
                "phishing_pct_within_source": round(
                    (sub["binary_label"] == BINARY_PHISHING).mean(), 6
                ),
            }
        )
    return pd.DataFrame(rows)


def text_length_statistics(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    metrics = [
        ("subject_chars", "subject_char_length"),
        ("subject_words", "subject_word_count"),
        ("body_chars", "body_char_length"),
        ("body_words", "body_word_count"),
        ("combined_chars", "combined_char_length"),
        ("combined_words", "combined_word_count"),
    ]
    rows: list[dict[str, Any]] = []
    for cls in ["PHISHING", "HAM", "SPAM"]:
        sub = df[df["analysis_class"] == cls]
        if sub.empty:
            continue
        for col, metric_name in metrics:
            series = sub[col].astype(float)
            rows.append(
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "metric": metric_name,
                    "count": int(len(series)),
                    "mean": round(float(series.mean()), 2),
                    "median": round(float(series.median()), 2),
                    "p25": round(float(series.quantile(0.25)), 2),
                    "p75": round(float(series.quantile(0.75)), 2),
                    "p90": round(float(series.quantile(0.90)), 2),
                    "p95": round(float(series.quantile(0.95)), 2),
                    "p99": round(float(series.quantile(0.99)), 2),
                    "max": round(float(series.max()), 2),
                }
            )
    return pd.DataFrame(rows)


def missing_text_diagnostics(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    flags = {
        "subject_missing": "missing_subject",
        "body_missing": "missing_body",
        "combined_missing": "missing_combined_text",
    }
    for cls in ["PHISHING", "HAM", "SPAM"]:
        sub = df[df["analysis_class"] == cls]
        n = len(sub)
        if n == 0:
            continue
        for flag_col, label in flags.items():
            cnt = int(sub[flag_col].sum())
            rows.append(
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "diagnostic": label,
                    "count": cnt,
                    "rate": round(cnt / n, 6),
                }
            )
        short_body = int((sub["body_words"] <= 5).sum())
        short_combined = int((sub["combined_words"] <= 10).sum())
        long_body = int((sub["body_chars"] >= sub["body_chars"].quantile(0.99)).sum())
        rows.extend(
            [
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "diagnostic": "body_words_le_5",
                    "count": short_body,
                    "rate": round(short_body / n, 6),
                },
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "diagnostic": "combined_words_le_10",
                    "count": short_combined,
                    "rate": round(short_combined / n, 6),
                },
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "diagnostic": "body_chars_ge_p99",
                    "count": long_body,
                    "rate": round(long_body / n, 6),
                },
            ]
        )
        subject_only = int((~sub["subject_missing"] & sub["body_missing"]).sum())
        body_only = int((sub["subject_missing"] & ~sub["body_missing"]).sum())
        rows.extend(
            [
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "diagnostic": "subject_present_body_missing",
                    "count": subject_only,
                    "rate": round(subject_only / n, 6),
                },
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "diagnostic": "body_present_subject_missing",
                    "count": body_only,
                    "rate": round(body_only / n, 6),
                },
            ]
        )
    return pd.DataFrame(rows)


def html_structure_diagnostics(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cls in ["PHISHING", "HAM", "SPAM"]:
        sub = df[df["analysis_class"] == cls]
        n = len(sub)
        if n == 0:
            continue
        combined = sub["combined_text"]
        for name, pattern in HTML_PATTERNS.items():
            cnt = int(combined.str.contains(pattern, regex=True, na=False).sum())
            rows.append(
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "html_indicator": name,
                    "count": cnt,
                    "prevalence": round(cnt / n, 6),
                }
            )
    return pd.DataFrame(rows)


def url_presence_diagnostics(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    url_counts = df["combined_text"].str.findall(URL_PATTERN).map(len)
    df = df.copy()
    df["url_count"] = url_counts
    df["has_url"] = df["url_count"] > 0

    for cls in ["PHISHING", "HAM", "SPAM"]:
        sub = df[df["analysis_class"] == cls]
        n = len(sub)
        if n == 0:
            continue
        has_url = int(sub["has_url"].sum())
        rows.append(
            {
                "partition": partition,
                "analysis_class": cls,
                "metric": "records_with_url",
                "count": has_url,
                "rate": round(has_url / n, 6),
                "mean_urls_when_present": round(
                    float(sub.loc[sub["has_url"], "url_count"].mean()), 4
                )
                if has_url
                else 0.0,
            }
        )
    for source, sub in df.groupby("source_dataset"):
        n = len(sub)
        rows.append(
            {
                "partition": partition,
                "analysis_class": f"SOURCE:{source}",
                "metric": "records_with_url",
                "count": int(sub["has_url"].sum()),
                "rate": round(sub["has_url"].mean(), 6),
                "mean_urls_when_present": round(
                    float(sub.loc[sub["has_url"], "url_count"].mean()), 4
                )
                if sub["has_url"].any()
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def quality_diagnostics(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    combined = df["combined_text"]
    encoding_artifact = combined.str.contains(
        r"(?i)(?:=\?|charset=|quoted-printable|base64)", regex=True
    )
    repeated_boilerplate = combined.str.contains(
        r"(?i)(?:unsubscribe|view this email in your browser|do not reply)", regex=True
    )
    placeholder = combined.str.contains(
        r"(?i)(?:lorem ipsum|placeholder|TBD|<\s*insert)", regex=True
    )

    for cls in ["PHISHING", "HAM", "SPAM"]:
        sub = df[df["analysis_class"] == cls]
        n = len(sub)
        if n == 0:
            continue
        idx = sub.index
        for label, mask in [
            ("encoding_artifact_pattern", encoding_artifact.loc[idx]),
            ("repeated_boilerplate_pattern", repeated_boilerplate.loc[idx]),
            ("placeholder_like_pattern", placeholder.loc[idx]),
        ]:
            cnt = int(mask.sum())
            rows.append(
                {
                    "partition": partition,
                    "analysis_class": cls,
                    "quality_indicator": label,
                    "count": cnt,
                    "rate": round(cnt / n, 6),
                }
            )
    return pd.DataFrame(rows)


def leakage_group_eda(train: pd.DataFrame) -> pd.DataFrame:
    pos = train[train["binary_label"] == BINARY_PHISHING]
    neg = train[train["binary_label"] == BINARY_NON_PHISHING]

    rows: list[dict[str, Any]] = []
    for label, sub in [(BINARY_PHISHING, pos), (BINARY_NON_PHISHING, neg)]:
        sizes = sub.groupby("leakage_group_id").size()
        rows.append(
            {
                "binary_label": label,
                "group_count": int(sizes.shape[0]),
                "singleton_groups": int((sizes == 1).sum()),
                "non_singleton_groups": int((sizes > 1).sum()),
                "singleton_pct": round(float((sizes == 1).mean()), 6),
                "max_group_size": int(sizes.max()),
                "median_group_size": round(float(sizes.median()), 2),
                "p95_group_size": round(float(sizes.quantile(0.95)), 2),
            }
        )

    detail_rows: list[dict[str, Any]] = []
    neg_groups = (
        neg.groupby("leakage_group_id")
        .agg(
            group_size=("source_record_id", "count"),
            dominant_source=("source_dataset", lambda s: s.value_counts().index[0]),
            ham_count=("analysis_class", lambda s: int((s == "HAM").sum())),
            spam_count=("analysis_class", lambda s: int((s == "SPAM").sum())),
        )
        .reset_index()
        .sort_values("group_size", ascending=False)
    )
    for _, row in neg_groups.head(25).iterrows():
        size = int(row["group_size"])
        detail_rows.append(
            {
                "leakage_group_id": row["leakage_group_id"],
                "binary_label": BINARY_NON_PHISHING,
                "group_size": size,
                "dominant_source": row["dominant_source"],
                "ham_pct": round(row["ham_count"] / size, 6),
                "spam_pct": round(row["spam_count"] / size, 6),
            }
        )

    pos_groups = (
        pos.groupby("leakage_group_id")
        .agg(
            group_size=("source_record_id", "count"),
            dominant_source=("source_dataset", lambda s: s.value_counts().index[0]),
            dominant_pool=("positive_pool", lambda s: s.value_counts().index[0]),
        )
        .reset_index()
        .sort_values("group_size", ascending=False)
    )
    for _, row in pos_groups.head(15).iterrows():
        detail_rows.append(
            {
                "leakage_group_id": row["leakage_group_id"],
                "binary_label": BINARY_PHISHING,
                "group_size": int(row["group_size"]),
                "dominant_source": row["dominant_source"],
                "dominant_positive_pool": row["dominant_pool"],
                "ham_pct": None,
                "spam_pct": None,
            }
        )

    summary = pd.DataFrame(rows)
    detail = pd.DataFrame(detail_rows)
    detail.attrs["summary"] = summary
    return detail


def lexical_analysis_train(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    vectorizer = CountVectorizer(**EDA_VECTORIZER_CONFIG)
    classes = ["PHISHING", "HAM", "SPAM"]
    token_rows: list[dict[str, Any]] = []
    bigram_rows: list[dict[str, Any]] = []

    for cls in classes:
        sub = train[train["analysis_class"] == cls]
        if sub.empty:
            continue
        texts = sub["combined_text"].tolist()
        mat = vectorizer.fit_transform(texts)
        vocab = vectorizer.get_feature_names_out()
        dfreq = np.asarray(mat.sum(axis=0)).ravel()
        docfreq = np.asarray((mat > 0).sum(axis=0)).ravel()
        order = np.argsort(-dfreq)
        for rank, idx in enumerate(order[:50], start=1):
            token_rows.append(
                {
                    "analysis_class": cls,
                    "rank": rank,
                    "token": vocab[idx],
                    "document_frequency": int(docfreq[idx]),
                    "total_frequency": int(dfreq[idx]),
                    "analysis_only": True,
                }
            )

    bigram_vectorizer = CountVectorizer(**{**EDA_VECTORIZER_CONFIG, "ngram_range": (2, 2)})
    for cls in classes:
        sub = train[train["analysis_class"] == cls]
        if sub.empty:
            continue
        mat = bigram_vectorizer.fit_transform(sub["combined_text"].tolist())
        vocab = bigram_vectorizer.get_feature_names_out()
        dfreq = np.asarray(mat.sum(axis=0)).ravel()
        order = np.argsort(-dfreq)
        for rank, idx in enumerate(order[:30], start=1):
            bigram_rows.append(
                {
                    "analysis_class": cls,
                    "rank": rank,
                    "bigram": vocab[idx],
                    "total_frequency": int(dfreq[idx]),
                    "analysis_only": True,
                }
            )

    return pd.DataFrame(token_rows), pd.DataFrame(bigram_rows)


def exp04_implications(project_root: Path, train: pd.DataFrame) -> dict[str, Any]:
    path = project_root / EXP04_COMPOSITION_REL
    if not path.exists():
        return {"available": False, "note": "EXP04 composition artifact not found"}
    comp = pd.read_csv(path)
    natural = comp[(comp["ratio_name"] == "NATURAL") & (comp["seed"] == 42)].iloc[0]
    ratio_1_5 = comp[(comp["ratio_name"] == "1_5") & (comp["seed"] == 42)].iloc[0]
    ratio_1_10 = comp[(comp["ratio_name"] == "1_10") & (comp["seed"] == 42)].iloc[0]

    source_cols = [c for c in comp.columns if c.startswith("source_") and c.endswith("_pct")]
    deltas = []
    for col in source_cols:
        source = col.replace("source_", "").replace("_pct", "")
        deltas.append(
            {
                "source_dataset": source,
                "natural_pct": natural[col],
                "ratio_1_5_pct": ratio_1_5[col],
                "ratio_1_10_pct": ratio_1_10[col],
                "delta_1_5_vs_natural": round(ratio_1_5[col] - natural[col], 6),
                "delta_1_10_vs_natural": round(ratio_1_10[col] - natural[col], 6),
            }
        )

    neg = train[train["binary_label"] == BINARY_NON_PHISHING]
    rare_sources = neg["source_dataset"].value_counts(normalize=True)
    return {
        "available": True,
        "exp04_status": "TRAINING_RATIO_INCONCLUSIVE",
        "candidate_region": "1:5 to 1:10",
        "source_pct_deltas": deltas,
        "rare_source_note": {
            "ling_pct_train": round(float(rare_sources.get("ling", 0.0)), 6),
            "spamassassin_pct_train": round(float(rare_sources.get("spamassassin", 0.0)), 6),
        },
        "interpretation": (
            "EXP04 stratified nested sampling preserved source/subtype proportions within "
            "approximately 1–2 percentage points for the 1:5 and 1:10 configurations. The main "
            "residual risk in the candidate region is under-representation of long-tail lexical "
            "patterns tied to large CEAS-08 leakage groups rather than loss of entire sources."
        ),
    }


def _save_class_distribution_plot(train: pd.DataFrame, out_path: Path) -> None:
    counts = train["analysis_class"].value_counts().reindex(["PHISHING", "HAM", "SPAM"]).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index.astype(str), counts.values, color=["#c0392b", "#2980b9", "#8e44ad"])
    ax.set_title("TRAIN analysis-class distribution (raw counts)")
    ax.set_ylabel("Records")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(val):,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_source_composition_plot(source_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(source_df))
    width = 0.35
    ax.bar(x - width / 2, source_df["ham_count"], width, label="HAM")
    ax.bar(x + width / 2, source_df["spam_count"], width, label="SPAM")
    ax2 = ax.twinx()
    ax2.plot(x, source_df["phishing_count"], color="#c0392b", marker="o", label="PHISHING")
    ax.set_xticks(x)
    ax.set_xticklabels(source_df["source_dataset"], rotation=20, ha="right")
    ax.set_ylabel("Negative records")
    ax2.set_ylabel("Phishing records")
    ax.set_title("TRAIN records by source (class-associated sources)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_length_plot(train: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in zip(
        axes,
        ["body_words", "combined_words"],
        ["Body word count (log scale)", "Combined word count (log scale)"],
    ):
        data = [train.loc[train["analysis_class"] == cls, col].clip(lower=1) for cls in ["PHISHING", "HAM", "SPAM"]]
        ax.boxplot(data, tick_labels=["PHISHING", "HAM", "SPAM"], showfliers=False)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel("Words")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_html_prevalence_plot(html_train: pd.DataFrame, out_path: Path) -> None:
    pivot = html_train.pivot(index="analysis_class", columns="html_indicator", values="prevalence").fillna(0)
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("TRAIN HTML indicator prevalence")
    ax.set_ylabel("Prevalence")
    ax.legend(title="html_indicator", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_url_prevalence_plot(url_train: pd.DataFrame, out_path: Path) -> None:
    sub = url_train[
        (url_train["metric"] == "records_with_url")
        & (url_train["analysis_class"].isin(["PHISHING", "HAM", "SPAM"]))
    ]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(sub["analysis_class"], sub["rate"], color=["#c0392b", "#2980b9", "#8e44ad"])
    ax.set_title("TRAIN URL presence rate by analysis class")
    ax.set_ylabel("Prevalence")
    ax.set_ylim(0, min(1.0, float(sub["rate"].max()) * 1.2 + 0.05))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_leakage_group_plot(train: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, color in [(BINARY_PHISHING, "#c0392b"), (BINARY_NON_PHISHING, "#34495e")]:
        sizes = train[train["binary_label"] == label].groupby("leakage_group_id").size()
        ax.hist(sizes.clip(upper=50), bins=30, alpha=0.6, label=label, color=color)
    ax.set_title("TRAIN leakage-group size distribution (capped at 50 for display)")
    ax.set_xlabel("Group size")
    ax.set_ylabel("Number of groups")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_optional_pca_plot(train: pd.DataFrame, out_path: Path) -> None:
    parts = []
    for cls in ["PHISHING", "HAM", "SPAM"]:
        g = train[train["analysis_class"] == cls]
        parts.append(g.sample(min(len(g), 1500), random_state=42))
    sample = pd.concat(parts, ignore_index=True)
    vectorizer = TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 1))
    x = vectorizer.fit_transform(sample["combined_text"])
    svd = TruncatedSVD(n_components=2, random_state=42)
    coords = svd.fit_transform(x)
    fig, ax = plt.subplots(figsize=(8, 6))
    for cls, color in [("PHISHING", "#c0392b"), ("HAM", "#2980b9"), ("SPAM", "#8e44ad")]:
        mask = sample["analysis_class"] == cls
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.35, label=cls, color=color)
    ax.set_title("ANALYSIS-ONLY TRAIN subsample: TF-IDF → SVD-2D (exploratory)")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_methodology(project_root: Path) -> None:
    content = f"""# Email Corpus v1 — Exploratory Data Analysis Methodology

**EDA version:** `{EDA_VERSION}`

## Purpose

Read-only descriptive analysis of frozen Email Corpus v1 TRAIN and VALIDATION partitions
prior to training-policy confirmation and baseline modelling.

## Populations

| Population | Text inspected | Purpose |
|------------|----------------|---------|
| TRAIN | Yes | Primary exploratory discovery |
| VALIDATION | Yes (diagnostic comparison) | Non-training descriptive comparison |
| TEST | **No** | Hash/count metadata verification only |

## Boundaries

This EDA does **not**:

- modify frozen artifacts
- select training ratios or features
- train production models
- evaluate TEST content
- alter preprocessing or leakage groups

## Analyses performed

1. Partition/class/source composition
2. Source-shortcut risk quantification
3. Subject/body/combined text length and missingness
4. Lightweight HTML and URL prevalence diagnostics
5. TRAIN-only lexical frequency summaries (analysis-only vectorizer)
6. Quality/artifact pattern diagnostics
7. Leakage-group descriptive characteristics
8. EXP04 training-ratio implications (read-only context)

## Interpretation policy

Observed class imbalance, source association, and text-length differences are documented
as modelling risks, not blockers, unless they indicate data-integrity failure.
"""
    (project_root / REPORT_DIR_REL / "eda_methodology.md").write_text(content, encoding="utf-8")


def determine_eda_status(
    verification: dict[str, Any],
    post_hashes: dict[str, Any],
) -> str:
    if verification["verification_status"] != "PASS":
        return "EDA_BLOCKER_IDENTIFIED"
    if not post_hashes.get("unchanged", False):
        return "EDA_BLOCKER_IDENTIFIED"
    return "EDA_COMPLETE_READY_FOR_NEXT_EXPERIMENT"


def run_email_eda(project_root: Path, *, write_outputs: bool = True) -> dict[str, Any]:
    project_root = Path(project_root)
    report_dir = project_root / REPORT_DIR_REL
    figures_dir = project_root / FIGURES_DIR_REL
    if write_outputs:
        report_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

    verification = verify_frozen_inputs(project_root)
    test_meta = verify_test_metadata_only(project_root)
    pre_hashes = {
        "train_sha256": verification["train_sha256"],
        "validation_sha256": verification["validation_sha256"],
        "test_sha256": verification["test_sha256"],
        "corpus_sha256": EXPECTED_CORPUS_SHA256,
    }

    train, validation = load_train_validation(project_root)

    class_df = class_composition_table(train, validation)
    source_train = source_composition_table(train, "TRAIN")
    source_val = source_composition_table(validation, "VALIDATION")
    source_df = pd.concat([source_train, source_val], ignore_index=True)

    length_train = text_length_statistics(train, "TRAIN")
    length_val = text_length_statistics(validation, "VALIDATION")
    length_df = pd.concat([length_train, length_val], ignore_index=True)

    missing_train = missing_text_diagnostics(train, "TRAIN")
    missing_val = missing_text_diagnostics(validation, "VALIDATION")
    missing_df = pd.concat([missing_train, missing_val], ignore_index=True)

    html_train = html_structure_diagnostics(train, "TRAIN")
    html_val = html_structure_diagnostics(validation, "VALIDATION")
    html_df = pd.concat([html_train, html_val], ignore_index=True)

    url_train = url_presence_diagnostics(train, "TRAIN")
    url_val = url_presence_diagnostics(validation, "VALIDATION")
    url_df = pd.concat([url_train, url_val], ignore_index=True)

    quality_train = quality_diagnostics(train, "TRAIN")
    quality_val = quality_diagnostics(validation, "VALIDATION")
    quality_df = pd.concat([quality_train, quality_val], ignore_index=True)

    leakage_detail = leakage_group_eda(train)
    token_df, bigram_df = lexical_analysis_train(train)
    exp04_ctx = exp04_implications(project_root, train)

    post_hashes = {
        "unchanged": all(
            sha256_file(project_root / rel) == pre_hashes[key]
            for rel, key in [
                (TRAIN_REL, "train_sha256"),
                (VALIDATION_REL, "validation_sha256"),
                (TEST_REL, "test_sha256"),
                (CORPUS_REL, "corpus_sha256"),
            ]
        )
    }

    length_lookup = length_train.set_index(["analysis_class", "metric"])["median"]
    key_findings = {
        "natural_imbalance_train": round(TRAIN_NEGATIVE / TRAIN_POSITIVE, 4),
        "source_class_association": "PHISHING sources (Nazario, PhishFuzzer) disjoint from negative sources",
        "train_median_body_words": {
            cls: float(length_lookup.get((cls, "body_word_count"), np.nan))
            for cls in ["PHISHING", "HAM", "SPAM"]
        },
        "url_prevalence_train": {
            row["analysis_class"]: row["rate"]
            for _, row in url_train[url_train["metric"] == "records_with_url"].iterrows()
            if row["analysis_class"] in {"PHISHING", "HAM", "SPAM"}
        },
        "exp04_context": exp04_ctx,
    }

    recommendations = [
        "Proceed to training-ratio confirmation experiment (EXP05) within EXP04 candidate region 1:5–1:10.",
        "Document source-shortcut risk in baseline model interpretation; do not use source metadata as features.",
        "Consider HTML/URL indicators as candidate features only after separate feature-engineering validation.",
        "Retain frozen TEST untouched until final baseline evaluation stage.",
    ]

    status = determine_eda_status(verification, post_hashes)

    summary = {
        "eda_version": EDA_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "frozen_input_verification": verification,
        "test_metadata_only": test_meta,
        "populations_analysed": {
            "train_records": len(train),
            "validation_records": len(validation),
            "test_content_loaded": False,
        },
        "key_findings": key_findings,
        "recommendations": recommendations,
        "post_experiment_invariants": post_hashes,
        "python_version": sys.version,
        "platform": platform.platform(),
    }

    if write_outputs:
        write_methodology(project_root)
        class_df.to_csv(report_dir / "class_composition.csv", index=False)
        source_df.to_csv(report_dir / "source_composition.csv", index=False)
        length_df.to_csv(report_dir / "text_length_statistics.csv", index=False)
        missing_df.to_csv(report_dir / "missing_text_diagnostics.csv", index=False)
        html_df.to_csv(report_dir / "html_structure_diagnostics.csv", index=False)
        url_df.to_csv(report_dir / "url_presence_diagnostics.csv", index=False)
        quality_df.to_csv(report_dir / "quality_diagnostics.csv", index=False)
        leakage_detail.to_csv(report_dir / "leakage_group_eda.csv", index=False)
        token_df.to_csv(report_dir / "token_frequency_summary.csv", index=False)
        bigram_df.to_csv(report_dir / "bigram_frequency_summary.csv", index=False)
        (report_dir / "eda_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )

        _save_class_distribution_plot(train, figures_dir / "train_class_distribution.png")
        _save_source_composition_plot(source_train, figures_dir / "train_source_composition.png")
        _save_length_plot(train, figures_dir / "train_text_length_boxplots.png")
        _save_html_prevalence_plot(html_train, figures_dir / "train_html_prevalence.png")
        _save_url_prevalence_plot(url_train, figures_dir / "train_url_prevalence.png")
        _save_leakage_group_plot(train, figures_dir / "train_leakage_group_sizes.png")
        _save_optional_pca_plot(train, figures_dir / "train_tfidf_svd_exploratory.png")

    return summary
