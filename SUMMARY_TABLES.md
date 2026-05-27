# Summary Tables (Auto-generated Results)

Dokumen ini merangkum hasil utama dari:
- `outputs/tables/table_4_1_summary_statistical_analysis.csv`
- `outputs/tables/table_4_2_summary_regression_modeling.csv`
- `outputs/tables/table_4_3_summary_clustering_analysis.csv`

## Tabel 4.1 Summary Statistical Analysis

| Variabel / Uji | Nilai | Standard Nilai | Interpretasi |
|---|---:|---|---|
| Pearson Correlation (log_ratings_count_w vs log_popularity) | r = 0.486 | 0.40-0.59 = korelasi sedang (korelasi sedang) | Hubungan positif: semakin banyak rating, popularitas cenderung meningkat |
| Pearson p-value | < 0.001 | p < 0.05 = signifikan | Hubungan signifikan secara statistik |
| ANOVA (subject vs log_popularity) | F = 159.377 | F tinggi + p < 0.05 | Terdapat perbedaan popularitas antar subject |
| ANOVA p-value | < 0.001 | p < 0.05 = signifikan | Subject signifikan berpengaruh pada popularitas |
| T-Test Ebook vs Non-Ebook | t = 9.796 | \|t\| > 2 ~ signifikan | Perbedaan signifikan antara ebook dan non-ebook |
| Mean log_popularity Ebook | 5.462 | Lebih tinggi lebih baik | Ebook cenderung lebih populer |
| Mean log_popularity Non-Ebook | 4.478 | - | Non-ebook relatif lebih rendah |
| Shapiro-Wilk Normality | W = 0.976 | p > 0.05 = normal | Data tidak normal secara statistik |
| Shapiro p-value | < 0.001 | p < 0.05 = tidak normal | Distribusi masih skewed meskipun sudah log transform |
| Bartlett Test | < 0.001 | p > 0.05 = homogen | Varians antar grup tidak homogen |
| VIF tertinggi | 1.518 | VIF < 5 = aman | Tidak terdapat multikolinearitas serius |

## Tabel 4.2 Summary Regression Modeling

| Variabel / Metrik | Nilai | Standard Nilai | Interpretasi |
|---|---:|---|---|
| Train-Test Split | 80:20 | Standar umum ML | Pembagian data sudah baik |
| R² | 0.258 | > 0.25 = moderat | Model menjelaskan 25.8% variasi popularitas |
| MAE | 1.272 | Semakin kecil semakin baik | Error prediksi masih moderat |
| RMSE | 1.645 | Semakin kecil semakin baik | Variasi error masih cukup besar |
| F-statistic | 140.928 | Tinggi + p < 0.05 | Model signifikan secara keseluruhan |
| p-value model | < 0.001 | p < 0.05 = signifikan | Model regresi valid secara statistik |
| log_ratings_count_w coefficient | +0.861 | Positif signifikan | Jumlah rating menjadi faktor kuat |
| is_ebook coefficient | +0.645 | Positif signifikan | Ebook cenderung meningkatkan popularitas |
| log_edition_count_w coefficient | +0.358 | Positif signifikan | Buku dengan banyak edisi cenderung populer |
| log_number_of_pages_w coefficient | -0.240 | Negatif signifikan | Buku panjang cenderung sedikit kurang populer |
| book_age coefficient | -0.124 | Negatif signifikan | Usia buku cenderung menurunkan popularitas |
| ratings_average coefficient | Tidak signifikan | p > 0.05 | Rating rata-rata bukan prediktor utama |
| Multikolinearitas | Aman | VIF < 5 | Tidak ada masalah korelasi antar fitur |

## Tabel 4.3 Summary Clustering Analysis

| Variabel / Metrik | Nilai | Standard Nilai | Interpretasi |
|---|---:|---|---|
| Metode Clustering | K-Means | Metode standar clustering | Sesuai untuk data numerik |
| Jumlah Cluster | 4 | Berdasarkan elbow & silhouette | Pemilihan cluster cukup rasional |
| Silhouette Score | 0.364 | >0.50 baik, 0.25-0.50 moderat | Struktur cluster moderat |
| Cluster 1 | 1260 buku | Cluster terbesar | Buku dengan popularitas relatif lebih rendah |
| Cluster 2 | 652 buku | Cluster non-dominan | Buku populer dengan rating tinggi |
| Cluster 3 | 196 buku | Cluster non-dominan | Buku dengan popularitas relatif lebih rendah |
| Cluster 4 | 187 buku | Cluster non-dominan | Buku lama/klasik |
| Avg Popularity Cluster 2 | 7.273 | Tertinggi | Cluster buku paling populer |
| Avg Rating Cluster 1 | 4.324 | Tinggi | Cluster cenderung memiliki rating tinggi |
| Avg Book Age Cluster 4 | 141.989 tahun | Sangat tinggi | Cluster didominasi buku lama/klasik |

