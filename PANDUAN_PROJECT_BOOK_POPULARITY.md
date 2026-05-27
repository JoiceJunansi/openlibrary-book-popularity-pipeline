# Panduan End-to-End Project
## Analisis Faktor yang Mempengaruhi Popularitas Buku Digital (OpenLibrary)

Dokumen ini disusun untuk kondisi data kamu saat ini:
- File input: `books_raw.csv`
- Kondisi awal: data sudah hasil scraping dan sudah punya beberapa fitur turunan
- Ukuran data saat ini: 2.388 baris, 23 kolom

---

## 1) Tujuan dan Pertanyaan Riset

Tujuan utama:
1. Mengetahui faktor-faktor yang memengaruhi popularitas buku digital.
2. Membangun pipeline data science dari data mentah sampai laporan ilmiah.

Pertanyaan utama:
1. Faktor apa yang paling berpengaruh terhadap `edition_count`?
2. Apakah ada perbedaan popularitas antar genre?
3. Segmentasi buku seperti apa yang terbentuk dari karakteristik metadata dan engagement?

Definisi target popularitas utama:
- `edition_count` (target regresi)

Target tambahan (opsional):
- `ratings_count`, `engagement_score`

---

## 2) Struktur Folder yang Disarankan

```text
project/
  books_raw.csv
  data/
    interim/
    processed/
  notebooks/
    01_eda.ipynb
    02_stats.ipynb
    03_modeling.ipynb
  outputs/
    figures/
    tables/
    models/
  reports/
    final_report.docx
  src/
    01_data_quality.py
    02_preprocessing.py
    03_feature_engineering.py
    04_eda.py
    05_stats.py
    06_modeling_regression.py
    07_modeling_clustering.py
```

Minimal file output yang harus ada:
1. `books_clean.csv`
2. `books_final.csv`
3. Grafik EDA (PNG)
4. Tabel statistik (CSV)
5. Model summary + metrik (TXT/CSV)

---

## 3) Data Understanding (Kondisi Nyata Data Kamu)

Kolom utama yang sudah ada:
- Identitas: `key`, `title`, `author_name`, `subject`, `publisher`, `language`
- Waktu: `first_publish_year`, `book_age`, `publish_decade`
- Popularitas: `edition_count`
- Rating: `ratings_average`, `ratings_count`, `rating_ratio`, `has_rating`
- Engagement: `want_to_read_count`, `already_read_count`, `currently_reading_count`, `engagement_score`
- Akses: `ebook_access`, `is_ebook`
- Struktur konten: `number_of_pages`, `subject_count`, `author_count`

Catatan penting:
1. Missing value cukup tinggi di `ratings_average` (~34.7%) dan `number_of_pages` (~24.9%).
2. Baris data saat ini 2.388, jadi belum mencapai target 5.000-10.000.
3. Karena banyak fitur sudah tersedia, fokus pipeline bisa dipadatkan ke quality check, validasi fitur, modeling, dan interpretasi.

---

## 4) Tahap Pipeline yang Harus Kamu Jalankan

## Tahap A - Data Quality Check

Checklist:
1. Cek duplikasi berdasarkan `key` dan `title`.
2. Cek missing value per kolom.
3. Cek nilai tidak logis:
   - `first_publish_year` > tahun sekarang
   - `book_age` < 0
   - `edition_count` <= 0
4. Cek outlier ekstrem pada `edition_count`, `ratings_count`, `engagement_score`.

Contoh aturan cleaning:
1. Hapus duplikat `key`.
2. Isi `number_of_pages` dengan median per `subject`, fallback median global.
3. Isi `ratings_average` dan `ratings_count`:
   - opsi konservatif: median global
   - opsi robust: median per `subject`
4. Untuk kolom teks kosong (`publisher`, `subject`, `language`) isi `"unknown"`.
5. Simpan hasil ke `books_clean.csv`.

---

## Tahap B - Validasi dan Feature Engineering

Walau banyak fitur sudah ada, tetap validasi ulang:
1. `book_age = current_year - first_publish_year`
2. `is_ebook` konsisten dengan `ebook_access`
3. `engagement_score = want_to_read_count + already_read_count + currently_reading_count`
4. `rating_ratio = ratings_average / ratings_count` (hindari bagi nol)
5. Tambah `log_edition_count = log1p(edition_count)` untuk regresi yang lebih stabil

Fitur final untuk modeling:
1. Numerik:
   - `book_age`, `ratings_average`, `ratings_count`, `engagement_score`,
   - `number_of_pages`, `subject_count`, `author_count`, `is_ebook`
2. Kategorikal:
   - `subject`, `language`, `ebook_access`, `publish_decade`

Simpan hasil ke `books_final.csv`.

---

## Tahap C - EDA Wajib

Visual minimum:
1. Histogram: `edition_count`, `ratings_average`, `engagement_score`, `number_of_pages`
2. Boxplot: `edition_count` per `subject`
3. Scatterplot:
   - `ratings_count` vs `edition_count`
   - `engagement_score` vs `edition_count`
   - `book_age` vs `edition_count`
4. Heatmap korelasi variabel numerik
5. Barplot top genre dan top bahasa

Insight yang harus ditulis:
1. Distribusi popularitas sangat skewed atau tidak.
2. Apakah buku lama cenderung lebih banyak edisi.
3. Apakah engagement lebih kuat dari rating dalam menjelaskan popularitas.
4. Genre apa yang dominan dan bagaimana popularitasnya.

---

## Tahap D - Statistik Inferensia

## 1. Pearson Correlation
- Hitung korelasi numerik terhadap `edition_count`.
- Gunakan p-value untuk signifikansi.

## 2. ANOVA (Popularitas antar genre)
- H0: rata-rata `edition_count` sama antar genre.
- H1: minimal ada satu genre yang berbeda.
- Jika signifikan, lanjut post-hoc Tukey HSD (opsional tapi sangat bagus untuk laporan).

Format tabel hasil:
1. Nama uji
2. Statistik uji (r / F)
3. p-value
4. Keputusan (signifikan/tidak)
5. Interpretasi singkat

---

## Tahap E - Machine Learning Regresi

Target:
- `edition_count` (dan/atau `log_edition_count`)

Split data:
1. Train/Test = 80/20
2. `random_state=42`

Preprocessing:
1. Numerik: imputer median + standard scaler
2. Kategorikal: one-hot encoding
3. Gunakan `ColumnTransformer` + `Pipeline`

Baseline model:
1. Linear Regression

Evaluasi:
1. R2
2. MAE
3. RMSE

Interpretasi:
1. Tampilkan koefisien fitur (setelah encoding)
2. Jelaskan fitur yang efeknya paling besar (arah +/-, besaran relatif)

Catatan:
- Jika distribusi `edition_count` sangat right-skewed, latih model dengan target log (`log1p`) lalu inverse saat interpretasi.

---

## Tahap F - Machine Learning Clustering

Fitur clustering rekomendasi:
1. `book_age`
2. `ratings_average`
3. `engagement_score`
4. `edition_count`
5. `number_of_pages`

Langkah:
1. Imputasi missing numerik
2. Standardisasi fitur
3. Coba K = 2 sampai 8
4. Pilih K terbaik berdasarkan:
   - silhouette score (lebih besar lebih baik)
   - Davies-Bouldin index (lebih kecil lebih baik)

Output:
1. Label cluster pada setiap buku
2. Profil tiap cluster (rata-rata tiap fitur)
3. Narasi cluster (contoh: "buku lawas high-edition", "buku baru high-rating low-edition")

---

## 5) Template Narasi Hasil (Siap Tempel ke Laporan)

## Hasil Korelasi
"Variabel `engagement_score` menunjukkan korelasi [lemah/sedang/kuat] terhadap `edition_count` dengan p-value < 0.05, mengindikasikan keterlibatan pembaca berasosiasi dengan popularitas."

## Hasil ANOVA
"Uji ANOVA menunjukkan perbedaan rata-rata `edition_count` antar genre (F=..., p=...). Ini menunjukkan genre berkontribusi pada variasi popularitas buku digital."

## Hasil Regresi
"Model Linear Regression memperoleh R2=..., MAE=..., RMSE=.... Fitur yang paling berpengaruh adalah ..., sehingga popularitas cenderung meningkat ketika ... meningkat."

## Hasil Clustering
"K-Means dengan K=... menghasilkan silhouette score ... dan Davies-Bouldin ... . Ditemukan ... segmen utama buku, yaitu ... ."

---

## 6) Struktur Laporan Ilmiah (Bab per Bab)

## 1. Introduction
Isi:
1. Latar belakang pertumbuhan buku digital.
2. Pentingnya metadata dan behavioral analytics.
3. Gap riset.
4. Tujuan penelitian.

## 2. Literature Review
Isi:
1. Digital library ecosystem.
2. Popularity prediction.
3. Behavioral analytics.
4. Clustering untuk segmentasi konten.

## 3. Methodology
Isi:
1. Sumber data OpenLibrary.
2. Data pipeline.
3. Preprocessing + feature engineering.
4. Metode statistik (Pearson, ANOVA).
5. ML (regresi + clustering).
6. Metrik evaluasi.

## 4. Results and Discussion
Isi:
1. Karakteristik data.
2. Hasil EDA.
3. Hasil statistik.
4. Hasil model.
5. Implikasi ke perilaku pembaca digital.

## 5. Conclusion
Isi:
1. Faktor paling berpengaruh.
2. Ringkasan pola perilaku pembaca.
3. Implikasi praktis untuk digital library.

## 6. Limitation
Isi:
1. Missing value metadata.
2. Potensi bias bahasa/genre.
3. Proxy popularitas berbasis `edition_count`.

## 7. Future Work
Isi:
1. Topic modeling (NLP).
2. Recommendation system.
3. Model non-linear (Random Forest/XGBoost).

---

## 7) Checklist Final Sebelum Submit

1. Semua file output ada (`books_clean.csv`, `books_final.csv`, grafik, tabel metrik).
2. Semua grafik diberi judul, label sumbu, dan interpretasi.
3. Ada justifikasi pemilihan fitur dan model.
4. Ada pembahasan keterbatasan.
5. Kesimpulan menjawab langsung pertanyaan riset.

---

## 8) Rekomendasi Praktis untuk Kondisi Data Kamu Sekarang

Karena data saat ini 2.388 baris:
1. Tetap bisa lanjut analisis penuh untuk tugas kuliah.
2. Jika dosen mewajibkan skala lebih besar, tambah scraping sampai 5.000+.
3. Jika waktu mepet, prioritaskan:
   - quality check + cleaning yang rapi
   - EDA yang kuat
   - regresi baseline + clustering + interpretasi

Kualitas narasi dan interpretasi biasanya lebih menentukan nilai dibanding sekadar menambah kompleksitas model.

