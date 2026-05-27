#!/usr/bin/env python3
import ast
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "books_raw.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
REPORT_DIR = ROOT / "outputs" / "reports"


def ensure_dirs() -> None:
    for directory in (FIG_DIR, TABLE_DIR, REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def parse_list_string(value):
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return parsed
        except (SyntaxError, ValueError):
            return [text]
        return [str(parsed)]
    return [str(value)]


def first_item(value):
    items = parse_list_string(value)
    return items[0] if items else "unknown"


def save_plot(filepath: Path) -> None:
    plt.tight_layout()
    plt.savefig(filepath, dpi=140)
    plt.close()


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(INPUT_FILE)

    numeric_cols = [
        "first_publish_year",
        "book_age",
        "edition_count",
        "ratings_average",
        "ratings_count",
        "number_of_pages",
        "want_to_read_count",
        "already_read_count",
        "currently_reading_count",
        "engagement_score",
        "rating_ratio",
        "subject_count",
        "author_count",
        "is_ebook",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "subject" in df.columns:
        df["subject"] = df["subject"].fillna("unknown").astype(str)
    else:
        df["subject"] = "unknown"

    if "language" in df.columns:
        df["primary_language"] = df["language"].apply(first_item)
    else:
        df["primary_language"] = "unknown"

    # Summary metrics
    key_dupes = int(df.duplicated(subset=["key"]).sum()) if "key" in df.columns else 0
    title_dupes = int(df.duplicated(subset=["title"]).sum()) if "title" in df.columns else 0
    summary = pd.DataFrame(
        [
            ["n_rows", len(df)],
            ["n_columns", df.shape[1]],
            ["duplicate_key", key_dupes],
            ["duplicate_title", title_dupes],
            ["edition_count_mean", float(df["edition_count"].mean())],
            ["edition_count_median", float(df["edition_count"].median())],
            ["ratings_average_mean", float(df["ratings_average"].mean())],
            ["engagement_score_mean", float(df["engagement_score"].mean())],
        ],
        columns=["metric", "value"],
    )
    summary.to_csv(TABLE_DIR / "eda_summary_metrics.csv", index=False)

    missing = (
        df.isna()
        .mean()
        .sort_values(ascending=False)
        .rename("missing_ratio")
        .to_frame()
        .assign(missing_percent=lambda x: x["missing_ratio"] * 100)
    )
    missing.to_csv(TABLE_DIR / "eda_missing_values.csv")

    numeric_available = [c for c in numeric_cols if c in df.columns]
    describe = df[numeric_available].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).T
    describe.to_csv(TABLE_DIR / "eda_numeric_describe.csv")

    top_subjects = df["subject"].value_counts().head(15).rename_axis("subject").reset_index(name="count")
    top_subjects.to_csv(TABLE_DIR / "eda_top_subjects.csv", index=False)

    top_lang = (
        df["primary_language"].value_counts().head(15).rename_axis("primary_language").reset_index(name="count")
    )
    top_lang.to_csv(TABLE_DIR / "eda_top_languages.csv", index=False)

    # Histogram plots
    hist_cols = ["edition_count", "ratings_average", "engagement_score", "number_of_pages"]
    for col in hist_cols:
        if col not in df.columns:
            continue
        plt.figure(figsize=(8, 5))
        clean = df[col].dropna()
        plt.hist(clean, bins=35, edgecolor="black")
        plt.title(f"Histogram of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        save_plot(FIG_DIR / f"hist_{col}.png")

    # Boxplot edition_count by top subjects
    subjects = df["subject"].value_counts().head(10).index.tolist()
    subset = df[df["subject"].isin(subjects)].copy()
    subset = subset[["subject", "edition_count"]].dropna()
    box_data = [subset.loc[subset["subject"] == s, "edition_count"].values for s in subjects]
    plt.figure(figsize=(11, 6))
    plt.boxplot(box_data, labels=subjects, showfliers=False)
    plt.yscale("log")
    plt.title("Edition Count by Subject (Top 10, Log Scale)")
    plt.xlabel("Subject")
    plt.ylabel("Edition Count (log)")
    plt.xticks(rotation=35, ha="right")
    save_plot(FIG_DIR / "boxplot_edition_by_subject.png")

    # Scatter plots
    scatter_pairs = [
        ("ratings_count", "edition_count"),
        ("engagement_score", "edition_count"),
        ("book_age", "edition_count"),
    ]
    for x_col, y_col in scatter_pairs:
        if x_col not in df.columns or y_col not in df.columns:
            continue
        tmp = df[[x_col, y_col]].dropna()
        plt.figure(figsize=(8, 5))
        plt.scatter(tmp[x_col], tmp[y_col], alpha=0.4, s=14)
        plt.title(f"{x_col} vs {y_col}")
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        save_plot(FIG_DIR / f"scatter_{x_col}_vs_{y_col}.png")

    # Correlation heatmap
    corr_cols = [
        "edition_count",
        "book_age",
        "ratings_average",
        "ratings_count",
        "engagement_score",
        "number_of_pages",
        "subject_count",
        "author_count",
        "is_ebook",
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr = df[corr_cols].corr(numeric_only=True)
    corr.to_csv(TABLE_DIR / "eda_correlation_matrix.csv")

    plt.figure(figsize=(9, 7))
    matrix = corr.values
    im = plt.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr_cols)), corr_cols, rotation=45, ha="right")
    plt.yticks(range(len(corr_cols)), corr_cols)
    plt.title("Correlation Heatmap (Numeric Features)")
    save_plot(FIG_DIR / "heatmap_correlation.png")

    # Bar plot top subjects
    plt.figure(figsize=(10, 5))
    plt.bar(top_subjects["subject"], top_subjects["count"])
    plt.title("Top Subjects by Number of Books")
    plt.xlabel("Subject")
    plt.ylabel("Count")
    plt.xticks(rotation=35, ha="right")
    save_plot(FIG_DIR / "bar_top_subjects.png")

    # Bar plot top languages
    plt.figure(figsize=(10, 5))
    plt.bar(top_lang["primary_language"], top_lang["count"])
    plt.title("Top Languages by Number of Books")
    plt.xlabel("Primary Language")
    plt.ylabel("Count")
    plt.xticks(rotation=35, ha="right")
    save_plot(FIG_DIR / "bar_top_languages.png")

    # Quick textual EDA report
    strongest_corr_feature = None
    strongest_corr_value = None
    if "edition_count" in corr.columns:
        s = corr["edition_count"].drop(labels=["edition_count"], errors="ignore").dropna()
        if not s.empty:
            strongest_corr_feature = str(s.abs().idxmax())
            strongest_corr_value = float(s.loc[strongest_corr_feature])

    right_skew = float(df["edition_count"].dropna().skew()) if "edition_count" in df.columns else np.nan
    top_subject_name = str(top_subjects.iloc[0]["subject"]) if not top_subjects.empty else "unknown"
    top_language_name = str(top_lang.iloc[0]["primary_language"]) if not top_lang.empty else "unknown"

    report_lines = [
        "# EDA Report - Books Popularity",
        "",
        "## Dataset Snapshot",
        f"- Rows: {len(df)}",
        f"- Columns: {df.shape[1]}",
        f"- Duplicate by key: {key_dupes}",
        f"- Duplicate by title: {title_dupes}",
        "",
        "## Missing Data (Top 5)",
    ]
    for idx, row in missing.head(5).iterrows():
        report_lines.append(f"- {idx}: {row['missing_percent']:.2f}%")

    report_lines.extend(
        [
            "",
            "## Early Insights",
            f"- Most frequent subject: {top_subject_name}",
            f"- Most frequent language: {top_language_name}",
            f"- Edition count skewness: {right_skew:.3f} (positive means right-skewed)",
        ]
    )

    if strongest_corr_feature is not None:
        report_lines.append(
            f"- Strongest linear relation with edition_count: {strongest_corr_feature} (corr={strongest_corr_value:.3f})"
        )

    report_lines.extend(
        [
            "",
            "## Generated Artifacts",
            "- Tables: outputs/tables/eda_*.csv",
            "- Figures: outputs/figures/*.png",
        ]
    )

    (REPORT_DIR / "eda_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("EDA completed. Outputs saved to outputs/ directory.")


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    main()
