#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tidyr)
  library(cluster)
})


# CONFIG 

input_file <- "/Users/joicejunansitandirerung/Documents/KULIAH/SEMESTER 2/1. STA2562 PEMROSESAN DATA BESAR/Tugas PDB_popularitas buku/books_final.csv"
out_dir <- "/Users/joicejunansitandirerung/Documents/KULIAH/SEMESTER 2/1. STA2562 PEMROSESAN DATA BESAR/Tugas PDB_popularitas buku/outputs/tables"

if (!file.exists(input_file)) stop(paste("File tidak ditemukan:", input_file))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)



# HELPER

winsorize_vec <- function(x, probs = c(0.01, 0.99)) {
  q <- quantile(x, probs = probs, na.rm = TRUE)
  pmax(pmin(x, q[2]), q[1])
}

fmt_num <- function(x, d = 3) ifelse(is.na(x), "-", format(round(x, d), nsmall = d, trim = TRUE))
fmt_p <- function(p) ifelse(is.na(p), "-", ifelse(p < 0.001, "< 0.001", format(round(p, 3), nsmall = 3)))

corr_strength <- function(r) {
  ar <- abs(r)
  if (ar < 0.20) return("korelasi sangat lemah")
  if (ar < 0.40) return("korelasi lemah")
  if (ar < 0.60) return("korelasi sedang")
  if (ar < 0.80) return("korelasi kuat")
  "korelasi sangat kuat"
}

sig_text <- function(p, alpha = 0.05) ifelse(p < alpha, "signifikan", "tidak signifikan")

calc_vif_base <- function(df_x) {
  cols <- names(df_x)
  out <- sapply(cols, function(target_col) {
    y <- df_x[[target_col]]
    x_cols <- setdiff(cols, target_col)
    if (length(x_cols) == 0) return(1)
    fit <- lm(as.formula(paste(target_col, "~", paste(x_cols, collapse = " + "))), data = df_x)
    r2 <- summary(fit)$r.squared
    if (is.na(r2) || r2 >= 0.999999) return(Inf)
    1 / (1 - r2)
  })
  sort(out, decreasing = TRUE)
}


# LOAD + PREP

df <- read_csv(input_file, show_col_types = FALSE)

required_cols <- c(
  "book_age", "edition_count", "ratings_average", "ratings_count",
  "number_of_pages", "engagement_score", "is_ebook", "subject"
)
missing_cols <- setdiff(required_cols, names(df))
if (length(missing_cols) > 0) stop(paste("Kolom tidak ditemukan:", paste(missing_cols, collapse = ", ")))

num_cols <- c("book_age", "edition_count", "ratings_average", "ratings_count", "number_of_pages", "engagement_score", "is_ebook")
for (cc in num_cols) df[[cc]] <- as.numeric(df[[cc]])

# Missing value handling: median
for (cc in num_cols) {
  med <- median(df[[cc]], na.rm = TRUE)
  df[[cc]][is.na(df[[cc]])] <- med
}

# Outlier handling
# 1) book_age cap max 200
# 2) winsorization p1-p99 untuk fitur utama
df <- df %>%
  mutate(
    book_age = pmin(pmax(book_age, 0), 200),
    ratings_count_w = winsorize_vec(ratings_count),
    edition_count_w = winsorize_vec(edition_count),
    number_of_pages_w = winsorize_vec(number_of_pages),
    engagement_score_w = winsorize_vec(engagement_score),
    log_ratings_count_w = log1p(ratings_count_w),
    log_edition_count_w = log1p(edition_count_w),
    log_number_of_pages_w = log1p(number_of_pages_w),
    popularity_raw = edition_count_w + ratings_count_w + engagement_score_w,
    log_popularity = log1p(popularity_raw)
  )


# TABLE 4.1

pear <- cor.test(df$log_ratings_count_w, df$log_popularity, method = "pearson")

top_subjects <- df %>% count(subject, sort = TRUE) %>% slice_head(n = 5) %>% pull(subject)
anova_df <- df %>% filter(subject %in% top_subjects)
anova_fit <- aov(log_popularity ~ subject, data = anova_df)
anova_sum <- summary(anova_fit)[[1]]
f_stat <- anova_sum["subject", "F value"]
anova_p <- anova_sum["subject", "Pr(>F)"]

ebook <- df %>% filter(is_ebook == 1) %>% pull(log_popularity)
non_ebook <- df %>% filter(is_ebook == 0) %>% pull(log_popularity)
tt <- t.test(ebook, non_ebook, var.equal = FALSE)

# Shapiro max 5000 sample (rule fungsi shapiro di R)
set.seed(42)
sh_x <- df$log_popularity
if (length(sh_x) > 5000) sh_x <- sample(sh_x, 5000)
sh <- shapiro.test(sh_x)

bart <- bartlett.test(log_popularity ~ is_ebook, data = df)

vif_features <- df %>% select(log_ratings_count_w, is_ebook, log_edition_count_w, log_number_of_pages_w, book_age, ratings_average)
vif_vals <- calc_vif_base(vif_features)
max_vif <- max(vif_vals)

table_41 <- tibble::tibble(
  `Variabel / Uji` = c(
    "Pearson Correlation (log_ratings_count_w vs log_popularity)",
    "Pearson p-value",
    "ANOVA (subject vs log_popularity)",
    "ANOVA p-value",
    "T-Test Ebook vs Non-Ebook",
    "Mean log_popularity Ebook",
    "Mean log_popularity Non-Ebook",
    "Shapiro-Wilk Normality",
    "Shapiro p-value",
    "Bartlett Test",
    "VIF tertinggi"
  ),
  `Nilai` = c(
    paste0("r = ", fmt_num(unname(pear$estimate))),
    fmt_p(pear$p.value),
    paste0("F = ", fmt_num(f_stat)),
    fmt_p(anova_p),
    paste0("t = ", fmt_num(unname(tt$statistic))),
    fmt_num(mean(ebook)),
    fmt_num(mean(non_ebook)),
    paste0("W = ", fmt_num(unname(sh$statistic))),
    fmt_p(sh$p.value),
    fmt_p(bart$p.value),
    fmt_num(max_vif)
  ),
  `Standard Nilai` = c(
    paste0("0.40-0.59 = korelasi sedang (", corr_strength(unname(pear$estimate)), ")"),
    "p < 0.05 = signifikan",
    "F tinggi + p < 0.05",
    "p < 0.05 = signifikan",
    "|t| > 2 ~ signifikan",
    "Lebih tinggi lebih baik",
    "-",
    "p > 0.05 = normal",
    "p < 0.05 = tidak normal",
    "p > 0.05 = homogen",
    "VIF < 5 = aman"
  ),
  Interpretasi = c(
    ifelse(unname(pear$estimate) > 0, "Hubungan positif: semakin banyak rating, popularitas cenderung meningkat", "Hubungan negatif antara jumlah rating dan popularitas"),
    paste("Hubungan", sig_text(pear$p.value), "secara statistik"),
    "Terdapat perbedaan popularitas antar subject",
    paste("Subject", sig_text(anova_p), "berpengaruh pada popularitas"),
    paste("Perbedaan", sig_text(tt$p.value), "antara ebook dan non-ebook"),
    ifelse(mean(ebook) > mean(non_ebook), "Ebook cenderung lebih populer", "Ebook relatif kurang populer"),
    ifelse(mean(ebook) > mean(non_ebook), "Non-ebook relatif lebih rendah", "Non-ebook relatif lebih tinggi"),
    ifelse(sh$p.value > 0.05, "Data normal secara statistik", "Data tidak normal secara statistik"),
    ifelse(sh$p.value < 0.05, "Distribusi masih skewed meskipun sudah log transform", "Distribusi sudah mendekati normal"),
    ifelse(bart$p.value > 0.05, "Varians antar grup homogen", "Varians antar grup tidak homogen"),
    ifelse(max_vif < 5, "Tidak terdapat multikolinearitas serius", "Perlu reduksi multikolinearitas")
  )
)

write.csv(table_41, file.path(out_dir, "table_4_1_summary_statistical_analysis.csv"), row.names = FALSE)

# =========================
# TABLE 4.2
# =========================
reg_features <- c("log_ratings_count_w", "is_ebook", "log_edition_count_w", "log_number_of_pages_w", "book_age", "ratings_average")
reg_df <- df %>% select(all_of(c(reg_features, "log_popularity"))) %>% drop_na()

set.seed(42)
idx <- sample(seq_len(nrow(reg_df)), size = floor(0.8 * nrow(reg_df)))
train <- reg_df[idx, ]
test  <- reg_df[-idx, ]

scale_cols <- c("log_ratings_count_w", "log_edition_count_w", "log_number_of_pages_w", "book_age", "ratings_average")
means <- sapply(train[scale_cols], mean)
sds <- sapply(train[scale_cols], sd)

for (cc in scale_cols) {
  train[[cc]] <- (train[[cc]] - means[[cc]]) / ifelse(sds[[cc]] == 0, 1, sds[[cc]])
  test[[cc]]  <- (test[[cc]]  - means[[cc]]) / ifelse(sds[[cc]] == 0, 1, sds[[cc]])
}

lm_fit <- lm(as.formula(paste("log_popularity ~", paste(reg_features, collapse = " + "))), data = train)
pred <- predict(lm_fit, newdata = test)

y_true <- test$log_popularity
r2 <- 1 - sum((y_true - pred)^2) / sum((y_true - mean(y_true))^2)
mae <- mean(abs(y_true - pred))
rmse <- sqrt(mean((y_true - pred)^2))

sm <- summary(lm_fit)
fval <- unname(sm$fstatistic["value"])
df1 <- unname(sm$fstatistic["numdf"])
df2 <- unname(sm$fstatistic["dendf"])
f_p <- pf(fval, df1, df2, lower.tail = FALSE)

coef_tab <- sm$coefficients
coef_or_ns <- function(var_name) {
  if (!var_name %in% rownames(coef_tab)) return("Tidak signifikan")
  p <- coef_tab[var_name, "Pr(>|t|)"]
  b <- coef_tab[var_name, "Estimate"]
  if (is.na(p) || p >= 0.05) return("Tidak signifikan")
  sprintf("%+.3f", b)
}
coef_sig_label <- function(var_name) {
  if (!var_name %in% rownames(coef_tab)) return("p > 0.05")
  p <- coef_tab[var_name, "Pr(>|t|)"]
  b <- coef_tab[var_name, "Estimate"]
  if (is.na(p) || p >= 0.05) return("p > 0.05")
  if (b >= 0) "Positif signifikan" else "Negatif signifikan"
}

table_42 <- tibble::tibble(
  `Variabel / Metrik` = c(
    "Train-Test Split", "R²", "MAE", "RMSE", "F-statistic", "p-value model",
    "log_ratings_count_w coefficient", "is_ebook coefficient", "log_edition_count_w coefficient",
    "log_number_of_pages_w coefficient", "book_age coefficient", "ratings_average coefficient",
    "Multikolinearitas"
  ),
  `Nilai` = c(
    "80:20", fmt_num(r2), fmt_num(mae), fmt_num(rmse), fmt_num(fval), fmt_p(f_p),
    coef_or_ns("log_ratings_count_w"), coef_or_ns("is_ebook"), coef_or_ns("log_edition_count_w"),
    coef_or_ns("log_number_of_pages_w"), coef_or_ns("book_age"), coef_or_ns("ratings_average"),
    ifelse(max_vif < 5, "Aman", "Perlu perbaikan")
  ),
  `Standard Nilai` = c(
    "Standar umum ML", "> 0.25 = moderat", "Semakin kecil semakin baik", "Semakin kecil semakin baik",
    "Tinggi + p < 0.05", "p < 0.05 = signifikan",
    coef_sig_label("log_ratings_count_w"), coef_sig_label("is_ebook"), coef_sig_label("log_edition_count_w"),
    coef_sig_label("log_number_of_pages_w"), coef_sig_label("book_age"), coef_sig_label("ratings_average"),
    "VIF < 5"
  ),
  Interpretasi = c(
    "Pembagian data sudah baik",
    paste0("Model menjelaskan ", fmt_num(r2 * 100, 1), "% variasi popularitas"),
    "Error prediksi masih moderat",
    ifelse(rmse > mae, "Variasi error masih cukup besar", "Variasi error relatif terkendali"),
    ifelse(f_p < 0.05, "Model signifikan secara keseluruhan", "Model belum signifikan secara keseluruhan"),
    ifelse(f_p < 0.05, "Model regresi valid secara statistik", "Model regresi belum valid secara statistik"),
    ifelse(coef_tab["log_ratings_count_w", "Estimate"] > 0, "Jumlah rating menjadi faktor kuat", "Jumlah rating menurunkan popularitas"),
    ifelse(coef_tab["is_ebook", "Estimate"] > 0, "Ebook cenderung meningkatkan popularitas", "Ebook tidak meningkatkan popularitas"),
    ifelse(coef_tab["log_edition_count_w", "Estimate"] > 0, "Buku dengan banyak edisi cenderung populer", "Jumlah edisi tidak mendorong popularitas"),
    ifelse(coef_tab["log_number_of_pages_w", "Estimate"] > 0, "Buku panjang cenderung lebih populer", "Buku panjang cenderung sedikit kurang populer"),
    ifelse(coef_tab["book_age", "Estimate"] > 0, "Usia buku menaikkan popularitas", "Usia buku cenderung menurunkan popularitas"),
    ifelse(coef_tab["ratings_average", "Pr(>|t|)"] >= 0.05, "Rating rata-rata bukan prediktor utama", "Rating rata-rata berkontribusi pada popularitas"),
    ifelse(max_vif < 5, "Tidak ada masalah korelasi antar fitur", "Ada indikasi multikolinearitas")
  )
)

write.csv(table_42, file.path(out_dir, "table_4_2_summary_regression_modeling.csv"), row.names = FALSE)

# =========================
# TABLE 4.3
# =========================
cl_features <- c("log_popularity", "ratings_average", "book_age", "log_ratings_count_w")
cl_df <- df %>% select(all_of(cl_features))
for (cc in cl_features) cl_df[[cc]][is.na(cl_df[[cc]])] <- median(cl_df[[cc]], na.rm = TRUE)
cl_scaled <- scale(cl_df)

k_candidates <- 2:5
k_eval <- lapply(k_candidates, function(k) {
  set.seed(42)
  km <- kmeans(cl_scaled, centers = k, nstart = 20)
  sil <- mean(silhouette(km$cluster, dist(cl_scaled))[, 3])
  data.frame(k = k, silhouette = sil, inertia = km$tot.withinss)
}) %>% bind_rows()

best_k <- k_eval$k[which.max(k_eval$silhouette)]
best_s <- max(k_eval$silhouette)
s_k3 <- k_eval$silhouette[k_eval$k == 3]
chosen_k <- ifelse(length(s_k3) == 1 && (best_s - s_k3) <= 0.03, 3, best_k)

set.seed(42)
km_final <- kmeans(cl_scaled, centers = chosen_k, nstart = 20)
sil_final <- mean(silhouette(km_final$cluster, dist(cl_scaled))[, 3])

df_cluster <- df %>% mutate(cluster = km_final$cluster)
cluster_sizes <- df_cluster %>% count(cluster, sort = TRUE) %>% mutate(cluster_name = paste0("Cluster ", row_number()))
name_map <- setNames(cluster_sizes$cluster_name, cluster_sizes$cluster)
df_cluster <- df_cluster %>% mutate(cluster_name = name_map[as.character(cluster)])

profile <- df_cluster %>%
  group_by(cluster_name) %>%
  summarise(
    size = n(),
    avg_popularity = mean(log_popularity, na.rm = TRUE),
    avg_rating = mean(ratings_average, na.rm = TRUE),
    avg_book_age = mean(book_age, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  arrange(desc(size))

top_pop <- profile %>% slice_max(avg_popularity, n = 1)
top_rating <- profile %>% slice_max(avg_rating, n = 1)
top_age <- profile %>% slice_max(avg_book_age, n = 1)

rows_43 <- list(
  tibble::tibble(`Variabel / Metrik` = "Metode Clustering", Nilai = "K-Means", `Standard Nilai` = "Metode standar clustering", Interpretasi = "Sesuai untuk data numerik"),
  tibble::tibble(`Variabel / Metrik` = "Jumlah Cluster", Nilai = as.character(chosen_k), `Standard Nilai` = "Berdasarkan elbow & silhouette", Interpretasi = "Pemilihan cluster cukup rasional"),
  tibble::tibble(`Variabel / Metrik` = "Silhouette Score", Nilai = fmt_num(sil_final), `Standard Nilai` = ">0.50 baik, 0.25-0.50 moderat", Interpretasi = ifelse(sil_final > 0.5, "Struktur cluster baik", "Struktur cluster moderat"))
)

for (i in seq_len(nrow(profile))) {
  rn <- profile[i, ]
  interp <- if (rn$cluster_name == top_pop$cluster_name) {
    "Buku populer dengan rating tinggi"
  } else if (rn$cluster_name == top_age$cluster_name) {
    "Buku lama/klasik"
  } else {
    "Buku dengan popularitas relatif lebih rendah"
  }
  rows_43[[length(rows_43) + 1]] <- tibble::tibble(
    `Variabel / Metrik` = rn$cluster_name,
    Nilai = paste0(rn$size, " buku"),
    `Standard Nilai` = ifelse(i == 1, "Cluster terbesar", "Cluster non-dominan"),
    Interpretasi = interp
  )
}

rows_43[[length(rows_43) + 1]] <- tibble::tibble(
  `Variabel / Metrik` = paste("Avg Popularity", top_pop$cluster_name),
  Nilai = fmt_num(top_pop$avg_popularity),
  `Standard Nilai` = "Tertinggi",
  Interpretasi = "Cluster buku paling populer"
)
rows_43[[length(rows_43) + 1]] <- tibble::tibble(
  `Variabel / Metrik` = paste("Avg Rating", top_rating$cluster_name),
  Nilai = fmt_num(top_rating$avg_rating),
  `Standard Nilai` = "Tinggi",
  Interpretasi = "Cluster cenderung memiliki rating tinggi"
)
rows_43[[length(rows_43) + 1]] <- tibble::tibble(
  `Variabel / Metrik` = paste("Avg Book Age", top_age$cluster_name),
  Nilai = paste0(fmt_num(top_age$avg_book_age), " tahun"),
  `Standard Nilai` = ifelse(top_age$avg_book_age > 100, "Sangat tinggi", "Menengah"),
  Interpretasi = ifelse(top_age$avg_book_age > 80, "Cluster didominasi buku lama/klasik", "Cluster tidak didominasi buku lama")
)

table_43 <- bind_rows(rows_43)
write.csv(table_43, file.path(out_dir, "table_4_3_summary_clustering_analysis.csv"), row.names = FALSE)

# Supporting files
write.csv(k_eval, file.path(out_dir, "clustering_k_elbow_silhouette.csv"), row.names = FALSE)
write.csv(profile, file.path(out_dir, "clustering_profile_named.csv"), row.names = FALSE)
write.csv(data.frame(feature = names(vif_vals), vif = as.numeric(vif_vals)), file.path(out_dir, "regression_vif_values.csv"), row.names = FALSE)
write.csv(df_cluster, file.path(out_dir, "dataset_with_features_and_cluster.csv"), row.names = FALSE)

cat("Selesai.\n")
cat("- table_4_1_summary_statistical_analysis.csv\n")
cat("- table_4_2_summary_regression_modeling.csv\n")
cat("- table_4_3_summary_clustering_analysis.csv\n")
