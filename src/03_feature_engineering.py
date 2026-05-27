#!/usr/bin/env python3
import ast
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "books_clean.csv"
OUTPUT_FILE = ROOT / "books_final.csv"


def parse_list(value):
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


def list_count(value) -> int:
    return len(parse_list(value))


def first_item(value) -> str:
    items = parse_list(value)
    return str(items[0]) if items else "unknown"


def main() -> None:
    df = pd.read_csv(INPUT_FILE)
    current_year = pd.Timestamp.today().year

    if "first_publish_year" in df.columns:
        df["book_age"] = current_year - pd.to_numeric(df["first_publish_year"], errors="coerce")
        df.loc[df["book_age"] < 0, "book_age"] = np.nan

    if "ebook_access" in df.columns:
        df["is_ebook"] = (~df["ebook_access"].fillna("no_ebook").str.lower().eq("no_ebook")).astype(int)

    for col in ["want_to_read_count", "already_read_count", "currently_reading_count"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    needed = {"want_to_read_count", "already_read_count", "currently_reading_count"}
    if needed.issubset(df.columns):
        df["engagement_score"] = (
            df["want_to_read_count"] + df["already_read_count"] + df["currently_reading_count"]
        )

    if {"ratings_average", "ratings_count"}.issubset(df.columns):
        avg = pd.to_numeric(df["ratings_average"], errors="coerce")
        count = pd.to_numeric(df["ratings_count"], errors="coerce")
        df["rating_ratio"] = np.where(count > 0, avg / count, np.nan)
        df["has_rating"] = (count > 0).astype(int)

    if "author_name" in df.columns:
        df["author_count"] = df["author_name"].apply(list_count).replace(0, 1)

    if "subject" in df.columns:
        # Subject in current data is mostly a single cleaned value; keep count for consistency.
        df["subject_count"] = df["subject"].apply(list_count).replace(0, 1)

    if "language" in df.columns:
        df["primary_language"] = df["language"].apply(first_item)

    if "first_publish_year" in df.columns:
        year = pd.to_numeric(df["first_publish_year"], errors="coerce")
        decade = (year // 10 * 10).astype("Int64")
        df["publish_decade"] = decade.astype(str).str.replace("<NA>", "unknown") + "s"

    if "edition_count" in df.columns:
        target = pd.to_numeric(df["edition_count"], errors="coerce")
        df["log_edition_count"] = np.log1p(target)

    OUTPUT_FILE.write_text(df.to_csv(index=False), encoding="utf-8")
    print(f"Saved final feature data: {OUTPUT_FILE} | shape={df.shape}")


if __name__ == "__main__":
    main()
