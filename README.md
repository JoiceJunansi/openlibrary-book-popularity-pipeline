# Analisis Popularitas Buku Digital (OpenLibrary)

Project ini membangun pipeline data science end-to-end untuk menganalisis faktor yang memengaruhi popularitas buku digital menggunakan data OpenLibrary.

## Tujuan
- Mengidentifikasi faktor yang berpengaruh terhadap popularitas buku.
- Menyusun ringkasan statistik, model regresi, dan analisis clustering.
- Menyediakan artefak laporan siap pakai untuk kebutuhan akademik.

## Dataset
- Sumber utama: OpenLibrary API (hasil scraping lokal)
- File data:
  - `books_raw.csv`
  - `books_clean.csv`
  - `books_final.csv`

## Struktur Proyek
```text
.
├── books_raw.csv
├── books_clean.csv
├── books_final.csv
├── src/
│   ├── 02_preprocessing.py
│   ├── 03_feature_engineering.py
│   ├── 04_eda.py
│   ├── 05_stats.py
│   ├── 06_modeling_regression.py
│   ├── 07_modeling_clustering.py
│   └── 08_generate_summary_tables.py
├── outputs/
│   ├── figures/
│   ├── reports/
│   └── tables/
└── SUMMARY_TABLES.md
```

## Alur Pipeline
1. Data ingestion dan validasi awal.
2. Data cleaning dan handling missing value.
3. Outlier handling (`book_age` dibatasi maksimum 200, fitur numerik utama di-winsorize).
4. Feature engineering (`log_*`, popularity index).
5. EDA (histogram, scatter, heatmap, bar plot).
6. Statistik inferensia (Pearson, ANOVA, T-test, Shapiro, Bartlett, VIF).
7. Modeling regresi.
8. Modeling clustering.
9. Penyusunan tabel ringkasan.

## Cara Menjalankan (Python)
Jalankan berurutan:

```bash
python3 src/02_preprocessing.py
python3 src/03_feature_engineering.py
python3 src/04_eda.py
python3 src/05_stats.py
python3 src/06_modeling_regression.py
python3 src/07_modeling_clustering.py
python3 src/08_generate_summary_tables.py
```

## Output Utama
Folder: `outputs/tables`

- `table_4_1_summary_statistical_analysis.csv`
- `table_4_2_summary_regression_modeling.csv`
- `table_4_3_summary_clustering_analysis.csv`

Ringkasan tabel versi Markdown ada di:
- `SUMMARY_TABLES.md`

## Catatan
- Semua angka pada tabel ringkasan mengikuti output coding yang telah dijalankan pada dataset saat ini.
- Jika dataset diubah dan script dijalankan ulang, nilai pada tabel juga akan berubah.
