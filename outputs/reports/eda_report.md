# EDA Report - Books Popularity

## Dataset Snapshot
- Rows: 2388
- Columns: 24
- Duplicate by key: 93
- Duplicate by title: 289

## Missing Data (Top 5)
- rating_ratio: 34.72%
- ratings_average: 34.72%
- number_of_pages: 24.96%
- publisher: 13.86%
- already_read_count: 2.35%

## Early Insights
- Most frequent subject: science
- Most frequent language: eng
- Edition count skewness: 11.797 (positive means right-skewed)
- Strongest linear relation with edition_count: book_age (corr=0.451)

## Generated Artifacts
- Tables: outputs/tables/eda_*.csv
- Figures: outputs/figures/*.png