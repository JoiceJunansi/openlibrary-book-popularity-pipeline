#!/usr/bin/env python3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "books_raw.csv"
OUTPUT_FILE = ROOT / "books_clean.csv"


def main() -> None:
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

    if "key" in df.columns:
        df = df.drop_duplicates(subset=["key"], keep="first")
    elif "title" in df.columns:
        df = df.drop_duplicates(subset=["title"], keep="first")

    # Fill categorical missing values.
    for col in ["title", "author_name", "subject", "publisher", "language", "ebook_access"]:
        if col in df.columns:
            df[col] = df[col].fillna("unknown").astype(str)

    # Remove invalid years and derived age anomalies.
    current_year = pd.Timestamp.today().year
    if "first_publish_year" in df.columns:
        df.loc[(df["first_publish_year"] < 1000) | (df["first_publish_year"] > current_year), "first_publish_year"] = pd.NA

    if "book_age" in df.columns:
        df.loc[df["book_age"] < 0, "book_age"] = pd.NA

    if "edition_count" in df.columns:
        df.loc[df["edition_count"] <= 0, "edition_count"] = pd.NA
        df["edition_count"] = df["edition_count"].fillna(df["edition_count"].median())

    # Imputation strategy for core features.
    if "number_of_pages" in df.columns:
        if "subject" in df.columns:
            by_subject_pages = df.groupby("subject")["number_of_pages"].transform("median")
            df["number_of_pages"] = df["number_of_pages"].fillna(by_subject_pages)
        df["number_of_pages"] = df["number_of_pages"].fillna(df["number_of_pages"].median())

    for col in ["ratings_average", "ratings_count"]:
        if col in df.columns:
            if "subject" in df.columns:
                by_subject = df.groupby("subject")[col].transform("median")
                df[col] = df[col].fillna(by_subject)
            df[col] = df[col].fillna(df[col].median())

    for col in ["want_to_read_count", "already_read_count", "currently_reading_count", "engagement_score"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    OUTPUT_FILE.write_text(df.to_csv(index=False), encoding="utf-8")
    print(f"Saved cleaned data: {OUTPUT_FILE} | shape={df.shape}")


if __name__ == "__main__":
    main()

