#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "books_final.csv"
TABLE_DIR = ROOT / "outputs" / "tables"
REPORT_DIR = ROOT / "outputs" / "reports"


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    numeric_features = [
        "book_age",
        "ratings_average",
        "ratings_count",
        "engagement_score",
        "number_of_pages",
        "subject_count",
        "author_count",
        "is_ebook",
    ]

    # Pearson correlation vs target
    results = []
    target = "edition_count"
    for col in numeric_features:
        if col not in df.columns or target not in df.columns:
            continue
        temp = df[[col, target]].dropna()
        if len(temp) < 3:
            continue
        if temp[col].nunique() <= 1 or temp[target].nunique() <= 1:
            continue
        r, p = stats.pearsonr(temp[col], temp[target])
        results.append(
            {
                "feature": col,
                "n": len(temp),
                "pearson_r": float(r),
                "p_value": float(p),
                "significant_0_05": bool(p < 0.05),
            }
        )

    corr_df = pd.DataFrame(results).sort_values(by="pearson_r", key=np.abs, ascending=False)
    corr_df.to_csv(TABLE_DIR / "stats_pearson_vs_edition_count.csv", index=False)

    # One-way ANOVA by top subjects
    anova_row = {
        "test": "anova_edition_count_by_subject",
        "n_groups": np.nan,
        "f_stat": np.nan,
        "p_value": np.nan,
        "significant_0_05": np.nan,
        "groups": "",
    }
    if {"subject", "edition_count"}.issubset(df.columns):
        top_subjects = df["subject"].value_counts().head(5).index.tolist()
        groups = []
        used = []
        for sub in top_subjects:
            vals = pd.to_numeric(df.loc[df["subject"] == sub, "edition_count"], errors="coerce").dropna()
            if len(vals) >= 10:
                groups.append(vals.values)
                used.append(sub)
        if len(groups) >= 2:
            f_stat, p_value = stats.f_oneway(*groups)
            anova_row = {
                "test": "anova_edition_count_by_subject",
                "n_groups": len(groups),
                "f_stat": float(f_stat),
                "p_value": float(p_value),
                "significant_0_05": bool(p_value < 0.05),
                "groups": "|".join(used),
            }

    anova_df = pd.DataFrame([anova_row])
    anova_df.to_csv(TABLE_DIR / "stats_anova_subject.csv", index=False)

    lines = [
        "# Statistical Analysis Report",
        "",
        "## Pearson Correlation vs edition_count",
    ]
    if corr_df.empty:
        lines.append("- No valid Pearson result (insufficient numeric data).")
    else:
        top = corr_df.iloc[0]
        lines.append(
            f"- Strongest absolute correlation: {top['feature']} (r={top['pearson_r']:.3f}, p={top['p_value']:.4g})"
        )
        sig_count = int(corr_df["significant_0_05"].sum())
        lines.append(f"- Significant features at alpha 0.05: {sig_count}/{len(corr_df)}")

    lines.extend(["", "## ANOVA by Subject"])
    if pd.isna(anova_row["p_value"]):
        lines.append("- ANOVA not computed (insufficient subject group sizes).")
    else:
        lines.append(
            f"- F={anova_row['f_stat']:.3f}, p={anova_row['p_value']:.4g}, significant={anova_row['significant_0_05']}"
        )
        lines.append(f"- Groups used: {anova_row['groups']}")

    (REPORT_DIR / "stats_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Statistical analysis completed.")


if __name__ == "__main__":
    main()
