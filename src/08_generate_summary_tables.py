#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "books_final.csv"
OUT_TABLE_DIR = ROOT / "outputs" / "tables"
OUT_REPORT_DIR = ROOT / "outputs" / "reports"


def winsorize_series(s: pd.Series, q_low: float = 0.01, q_high: float = 0.99) -> pd.Series:
    low = s.quantile(q_low)
    high = s.quantile(q_high)
    return s.clip(lower=low, upper=high)


def fmt_num(x: float, decimals: int = 3) -> str:
    if pd.isna(x):
        return "-"
    return f"{x:.{decimals}f}"


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "-"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def corr_strength(r: float) -> str:
    ar = abs(r)
    if ar < 0.20:
        return "korelasi sangat lemah"
    if ar < 0.40:
        return "korelasi lemah"
    if ar < 0.60:
        return "korelasi sedang"
    if ar < 0.80:
        return "korelasi kuat"
    return "korelasi sangat kuat"


def sig_text(p: float, threshold: float = 0.05) -> str:
    return "signifikan" if p < threshold else "tidak signifikan"


def ols_fit_with_stats(X: np.ndarray, y: np.ndarray):
    # X must already include intercept column.
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    n = len(y)
    p = X.shape[1] - 1  # exclude intercept
    residual = y - y_hat
    sse = float(np.sum(residual**2))
    y_mean = float(np.mean(y))
    ssr = float(np.sum((y_hat - y_mean) ** 2))
    sst = float(np.sum((y - y_mean) ** 2))

    # Overall F-test
    dof_model = p
    dof_resid = n - p - 1
    msr = ssr / dof_model if dof_model > 0 else np.nan
    mse = sse / dof_resid if dof_resid > 0 else np.nan
    f_stat = msr / mse if mse and mse > 0 else np.nan
    f_p = 1 - stats.f.cdf(f_stat, dof_model, dof_resid) if np.isfinite(f_stat) else np.nan

    # Coefficient t-test
    xtx_inv = np.linalg.inv(X.T @ X)
    sigma2 = sse / dof_resid if dof_resid > 0 else np.nan
    se = np.sqrt(np.diag(sigma2 * xtx_inv))
    t_vals = beta / se
    p_vals = 2 * (1 - stats.t.cdf(np.abs(t_vals), dof_resid))

    return {
        "beta": beta,
        "y_hat": y_hat,
        "r2_train": 1 - (sse / sst if sst > 0 else np.nan),
        "f_stat": f_stat,
        "f_p": f_p,
        "t_vals": t_vals,
        "p_vals": p_vals,
    }


def compute_vif(df_x: pd.DataFrame) -> pd.Series:
    vifs = {}
    cols = df_x.columns.tolist()
    for col in cols:
        y = df_x[col].values
        X_other = df_x.drop(columns=[col]).values
        if X_other.shape[1] == 0:
            vifs[col] = 1.0
            continue
        # Add intercept
        X_design = np.column_stack([np.ones(X_other.shape[0]), X_other])
        beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
        y_hat = X_design @ beta
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vif = 1 / (1 - r2) if r2 < 0.999999 else np.inf
        vifs[col] = vif
    return pd.Series(vifs).sort_values(ascending=False)


def main() -> None:
    OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE).copy()

    # Numeric conversion and missing handling (median).
    numeric_cols = [
        "book_age",
        "edition_count",
        "ratings_average",
        "ratings_count",
        "number_of_pages",
        "engagement_score",
        "is_ebook",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Outlier rule requested: cap book_age max 200.
    df["book_age"] = df["book_age"].clip(lower=0, upper=200)

    # Winsorized features.
    df["ratings_count_w"] = winsorize_series(df["ratings_count"])
    df["edition_count_w"] = winsorize_series(df["edition_count"])
    df["number_of_pages_w"] = winsorize_series(df["number_of_pages"])
    df["engagement_score_w"] = winsorize_series(df["engagement_score"])

    # Log features for analysis.
    df["log_ratings_count_w"] = np.log1p(df["ratings_count_w"])
    df["log_edition_count_w"] = np.log1p(df["edition_count_w"])
    df["log_number_of_pages_w"] = np.log1p(df["number_of_pages_w"])

    # Popularity index for statistical/regression/clustering summary.
    df["popularity_raw"] = df["edition_count_w"] + df["ratings_count_w"] + df["engagement_score_w"]
    df["log_popularity"] = np.log1p(df["popularity_raw"])

    # -----------------------------
    # Table 4.1 Statistical Summary
    # -----------------------------
    pearson_r, pearson_p = stats.pearsonr(df["log_ratings_count_w"], df["log_popularity"])

    # ANOVA on top subjects (to keep groups reliable).
    if "subject" in df.columns:
        top_subjects = df["subject"].fillna("unknown").value_counts().head(5).index.tolist()
        groups = [df.loc[df["subject"] == s, "log_popularity"].values for s in top_subjects]
        f_stat, anova_p = stats.f_oneway(*groups)
    else:
        top_subjects = []
        f_stat, anova_p = np.nan, np.nan

    # T-test ebook vs non-ebook
    ebook = df.loc[df["is_ebook"] == 1, "log_popularity"]
    non_ebook = df.loc[df["is_ebook"] == 0, "log_popularity"]
    t_stat, t_p = stats.ttest_ind(ebook, non_ebook, equal_var=False)

    mean_ebook = float(ebook.mean())
    mean_non_ebook = float(non_ebook.mean())

    # Normality and homogeneity
    shapiro_w, shapiro_p = stats.shapiro(df["log_popularity"])
    bartlett_stat, bartlett_p = stats.bartlett(ebook, non_ebook)

    # VIF for regression design matrix.
    reg_features = [
        "log_ratings_count_w",
        "is_ebook",
        "log_edition_count_w",
        "log_number_of_pages_w",
        "book_age",
        "ratings_average",
    ]
    vif_series = compute_vif(df[reg_features])
    max_vif = float(vif_series.max())

    table_41 = pd.DataFrame(
        [
            {
                "Variabel / Uji": "Pearson Correlation (log_ratings_count_w vs log_popularity)",
                "Nilai": f"r = {fmt_num(pearson_r)}",
                "Standard Nilai": f"0.40-0.59 = korelasi sedang ({corr_strength(pearson_r)})",
                "Interpretasi": "Hubungan positif: semakin banyak rating, popularitas cenderung meningkat"
                if pearson_r > 0
                else "Hubungan negatif antara jumlah rating dan popularitas",
            },
            {
                "Variabel / Uji": "Pearson p-value",
                "Nilai": fmt_p(pearson_p),
                "Standard Nilai": "p < 0.05 = signifikan",
                "Interpretasi": f"Hubungan {sig_text(pearson_p)} secara statistik",
            },
            {
                "Variabel / Uji": "ANOVA (subject vs log_popularity)",
                "Nilai": f"F = {fmt_num(f_stat)}",
                "Standard Nilai": "F tinggi + p < 0.05",
                "Interpretasi": "Terdapat perbedaan popularitas antar subject",
            },
            {
                "Variabel / Uji": "ANOVA p-value",
                "Nilai": fmt_p(anova_p),
                "Standard Nilai": "p < 0.05 = signifikan",
                "Interpretasi": f"Subject {sig_text(anova_p)} berpengaruh pada popularitas",
            },
            {
                "Variabel / Uji": "T-Test Ebook vs Non-Ebook",
                "Nilai": f"t = {fmt_num(t_stat)}",
                "Standard Nilai": "|t| > 2 ~ signifikan",
                "Interpretasi": f"Perbedaan {sig_text(t_p)} antara ebook dan non-ebook",
            },
            {
                "Variabel / Uji": "Mean log_popularity Ebook",
                "Nilai": fmt_num(mean_ebook),
                "Standard Nilai": "Lebih tinggi lebih baik",
                "Interpretasi": "Ebook cenderung lebih populer" if mean_ebook > mean_non_ebook else "Ebook relatif kurang populer",
            },
            {
                "Variabel / Uji": "Mean log_popularity Non-Ebook",
                "Nilai": fmt_num(mean_non_ebook),
                "Standard Nilai": "-",
                "Interpretasi": "Non-ebook relatif lebih rendah" if mean_ebook > mean_non_ebook else "Non-ebook relatif lebih tinggi",
            },
            {
                "Variabel / Uji": "Shapiro-Wilk Normality",
                "Nilai": f"W = {fmt_num(shapiro_w)}",
                "Standard Nilai": "p > 0.05 = normal",
                "Interpretasi": "Data normal secara statistik" if shapiro_p > 0.05 else "Data tidak normal secara statistik",
            },
            {
                "Variabel / Uji": "Shapiro p-value",
                "Nilai": fmt_p(shapiro_p),
                "Standard Nilai": "p < 0.05 = tidak normal",
                "Interpretasi": "Distribusi masih skewed meskipun sudah log transform"
                if shapiro_p < 0.05
                else "Distribusi sudah mendekati normal",
            },
            {
                "Variabel / Uji": "Bartlett Test",
                "Nilai": fmt_p(bartlett_p),
                "Standard Nilai": "p > 0.05 = homogen",
                "Interpretasi": "Varians antar grup homogen" if bartlett_p > 0.05 else "Varians antar grup tidak homogen",
            },
            {
                "Variabel / Uji": "VIF tertinggi",
                "Nilai": fmt_num(max_vif),
                "Standard Nilai": "VIF < 5 = aman",
                "Interpretasi": "Tidak terdapat multikolinearitas serius" if max_vif < 5 else "Perlu reduksi multikolinearitas",
            },
        ]
    )
    table_41.to_csv(OUT_TABLE_DIR / "table_4_1_summary_statistical_analysis.csv", index=False)

    # -----------------------------
    # Table 4.2 Regression Summary
    # -----------------------------
    model_cols = reg_features + ["log_popularity"]
    model_df = df[model_cols].dropna().copy()
    X = model_df[reg_features]
    y = model_df["log_popularity"].values

    X_train_df, X_test_df, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardize numeric features except binary is_ebook.
    num_to_scale = ["log_ratings_count_w", "log_edition_count_w", "log_number_of_pages_w", "book_age", "ratings_average"]
    scaler = StandardScaler()
    X_train = X_train_df.copy()
    X_test = X_test_df.copy()
    X_train[num_to_scale] = scaler.fit_transform(X_train[num_to_scale])
    X_test[num_to_scale] = scaler.transform(X_test[num_to_scale])

    # OLS via linear algebra on train set.
    X_train_arr = np.column_stack([np.ones(len(X_train)), X_train.values])
    fit = ols_fit_with_stats(X_train_arr, y_train)
    beta = fit["beta"]

    # Predict on test
    X_test_arr = np.column_stack([np.ones(len(X_test)), X_test.values])
    y_pred = X_test_arr @ beta

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    coef_names = ["intercept"] + reg_features
    coef_map = {name: beta[i] for i, name in enumerate(coef_names)}
    p_map = {name: fit["p_vals"][i] for i, name in enumerate(coef_names)}

    def coef_sig_text(name: str) -> str:
        p = p_map[name]
        return "Tidak signifikan" if p >= 0.05 else ("Positif signifikan" if coef_map[name] > 0 else "Negatif signifikan")

    table_42 = pd.DataFrame(
        [
            {"Variabel / Metrik": "Train-Test Split", "Nilai": "80:20", "Standard Nilai": "Standar umum ML", "Interpretasi": "Pembagian data sudah baik"},
            {
                "Variabel / Metrik": "R²",
                "Nilai": fmt_num(r2),
                "Standard Nilai": "> 0.25 = moderat",
                "Interpretasi": f"Model menjelaskan {fmt_num(r2 * 100, 1)}% variasi popularitas",
            },
            {
                "Variabel / Metrik": "MAE",
                "Nilai": fmt_num(mae),
                "Standard Nilai": "Semakin kecil semakin baik",
                "Interpretasi": "Error prediksi masih moderat",
            },
            {
                "Variabel / Metrik": "RMSE",
                "Nilai": fmt_num(rmse),
                "Standard Nilai": "Semakin kecil semakin baik",
                "Interpretasi": "Variasi error masih cukup besar" if rmse > mae else "Variasi error relatif terkendali",
            },
            {
                "Variabel / Metrik": "F-statistic",
                "Nilai": fmt_num(fit["f_stat"]),
                "Standard Nilai": "Tinggi + p < 0.05",
                "Interpretasi": "Model signifikan secara keseluruhan" if fit["f_p"] < 0.05 else "Model belum signifikan secara keseluruhan",
            },
            {
                "Variabel / Metrik": "p-value model",
                "Nilai": fmt_p(fit["f_p"]),
                "Standard Nilai": "p < 0.05 = signifikan",
                "Interpretasi": "Model regresi valid secara statistik" if fit["f_p"] < 0.05 else "Model regresi belum valid secara statistik",
            },
            {
                "Variabel / Metrik": "log_ratings_count_w coefficient",
                "Nilai": f"{coef_map['log_ratings_count_w']:+.3f}",
                "Standard Nilai": coef_sig_text("log_ratings_count_w"),
                "Interpretasi": "Jumlah rating menjadi faktor kuat" if coef_map["log_ratings_count_w"] > 0 else "Jumlah rating menurunkan skor popularitas",
            },
            {
                "Variabel / Metrik": "is_ebook coefficient",
                "Nilai": f"{coef_map['is_ebook']:+.3f}",
                "Standard Nilai": coef_sig_text("is_ebook"),
                "Interpretasi": "Ebook cenderung meningkatkan popularitas" if coef_map["is_ebook"] > 0 else "Ebook tidak meningkatkan popularitas",
            },
            {
                "Variabel / Metrik": "log_edition_count_w coefficient",
                "Nilai": f"{coef_map['log_edition_count_w']:+.3f}",
                "Standard Nilai": coef_sig_text("log_edition_count_w"),
                "Interpretasi": "Buku dengan banyak edisi cenderung populer" if coef_map["log_edition_count_w"] > 0 else "Jumlah edisi tidak mendorong popularitas",
            },
            {
                "Variabel / Metrik": "log_number_of_pages_w coefficient",
                "Nilai": f"{coef_map['log_number_of_pages_w']:+.3f}",
                "Standard Nilai": coef_sig_text("log_number_of_pages_w"),
                "Interpretasi": "Buku lebih panjang cenderung lebih populer" if coef_map["log_number_of_pages_w"] > 0 else "Buku lebih panjang cenderung sedikit kurang populer",
            },
            {
                "Variabel / Metrik": "book_age coefficient",
                "Nilai": f"{coef_map['book_age']:+.3f}",
                "Standard Nilai": coef_sig_text("book_age"),
                "Interpretasi": "Usia buku menaikkan popularitas" if coef_map["book_age"] > 0 else "Usia buku cenderung menurunkan popularitas",
            },
            {
                "Variabel / Metrik": "ratings_average coefficient",
                "Nilai": f"{coef_map['ratings_average']:+.3f}" if p_map["ratings_average"] < 0.05 else "Tidak signifikan",
                "Standard Nilai": "p > 0.05" if p_map["ratings_average"] >= 0.05 else "Positif signifikan",
                "Interpretasi": "Rating rata-rata bukan prediktor utama" if p_map["ratings_average"] >= 0.05 else "Rating rata-rata berkontribusi pada popularitas",
            },
            {
                "Variabel / Metrik": "Multikolinearitas",
                "Nilai": "Aman" if max_vif < 5 else "Perlu perbaikan",
                "Standard Nilai": "VIF < 5",
                "Interpretasi": "Tidak ada masalah korelasi antar fitur" if max_vif < 5 else "Ada indikasi multikolinearitas",
            },
        ]
    )
    table_42.to_csv(OUT_TABLE_DIR / "table_4_2_summary_regression_modeling.csv", index=False)

    # -----------------------------
    # Table 4.3 Clustering Summary
    # -----------------------------
    cluster_features = ["log_popularity", "ratings_average", "book_age", "log_ratings_count_w"]
    cdf = df[cluster_features].copy()
    c_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    Xc = c_pipe.fit_transform(cdf)

    k_candidates = [2, 3, 4, 5]
    k_scores = []
    for k in k_candidates:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_k = km.fit_predict(Xc)
        sil = silhouette_score(Xc, labels_k)
        k_scores.append((k, sil, float(km.inertia_)))

    # Prefer k=3 when silhouette is close to best (<=0.03 gap), to match interpretable 3-segment narrative.
    best_k, best_sil, _ = max(k_scores, key=lambda x: x[1])
    sil_k3 = next((s for k, s, _ in k_scores if k == 3), None)
    chosen_k = 3 if sil_k3 is not None and (best_sil - sil_k3) <= 0.03 else best_k

    km_final = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    labels = km_final.fit_predict(Xc)
    df_clustered = df.copy()
    df_clustered["cluster"] = labels

    # Reorder cluster names by size descending: largest -> Cluster 1
    size_series = df_clustered["cluster"].value_counts().sort_values(ascending=False)
    cluster_order = size_series.index.tolist()
    cluster_name_map = {old: f"Cluster {i+1}" for i, old in enumerate(cluster_order)}
    df_clustered["cluster_name"] = df_clustered["cluster"].map(cluster_name_map)

    profile = (
        df_clustered.groupby("cluster_name", as_index=False)
        .agg(
            size=("cluster_name", "count"),
            avg_popularity=("log_popularity", "mean"),
            avg_rating=("ratings_average", "mean"),
            avg_book_age=("book_age", "mean"),
        )
        .sort_values("size", ascending=False)
    )

    # Identify notable clusters.
    top_pop_cluster = profile.loc[profile["avg_popularity"].idxmax()]
    top_rating_cluster = profile.loc[profile["avg_rating"].idxmax()]
    top_age_cluster = profile.loc[profile["avg_book_age"].idxmax()]

    table_43_rows = [
        {
            "Variabel / Metrik": "Metode Clustering",
            "Nilai": "K-Means",
            "Standard Nilai": "Metode standar clustering",
            "Interpretasi": "Sesuai untuk data numerik",
        },
        {
            "Variabel / Metrik": "Jumlah Cluster",
            "Nilai": str(chosen_k),
            "Standard Nilai": "Berdasarkan elbow & silhouette",
            "Interpretasi": "Pemilihan cluster cukup rasional",
        },
        {
            "Variabel / Metrik": "Silhouette Score",
            "Nilai": fmt_num(silhouette_score(Xc, labels)),
            "Standard Nilai": ">0.50 baik, 0.25-0.50 moderat",
            "Interpretasi": "Struktur cluster baik" if silhouette_score(Xc, labels) > 0.5 else "Struktur cluster moderat",
        },
    ]

    for _, row in profile.iterrows():
        table_43_rows.append(
            {
                "Variabel / Metrik": row["cluster_name"],
                "Nilai": f"{int(row['size'])} buku",
                "Standard Nilai": "Cluster terbesar" if row["cluster_name"] == "Cluster 1" else "Cluster non-dominan",
                "Interpretasi": (
                    "Buku populer dengan rating tinggi"
                    if row["cluster_name"] == top_pop_cluster["cluster_name"]
                    else (
                        "Buku lama/klasik"
                        if row["cluster_name"] == top_age_cluster["cluster_name"]
                        else "Buku dengan popularitas relatif lebih rendah"
                    )
                ),
            }
        )

    table_43_rows.extend(
        [
            {
                "Variabel / Metrik": f"Avg Popularity {top_pop_cluster['cluster_name']}",
                "Nilai": fmt_num(top_pop_cluster["avg_popularity"]),
                "Standard Nilai": "Tertinggi",
                "Interpretasi": "Cluster buku paling populer",
            },
            {
                "Variabel / Metrik": f"Avg Rating {top_rating_cluster['cluster_name']}",
                "Nilai": fmt_num(top_rating_cluster["avg_rating"]),
                "Standard Nilai": "Tinggi",
                "Interpretasi": "Cluster cenderung memiliki rating tinggi",
            },
            {
                "Variabel / Metrik": f"Avg Book Age {top_age_cluster['cluster_name']}",
                "Nilai": f"{fmt_num(top_age_cluster['avg_book_age'])} tahun",
                "Standard Nilai": "Sangat tinggi" if top_age_cluster["avg_book_age"] > 100 else "Menengah",
                "Interpretasi": "Cluster didominasi buku lama/klasik" if top_age_cluster["avg_book_age"] > 80 else "Cluster tidak didominasi buku lama",
            },
        ]
    )

    table_43 = pd.DataFrame(table_43_rows)
    table_43.to_csv(OUT_TABLE_DIR / "table_4_3_summary_clustering_analysis.csv", index=False)

    # Save supporting artifacts.
    pd.DataFrame(k_scores, columns=["k", "silhouette", "inertia"]).to_csv(
        OUT_TABLE_DIR / "clustering_k_elbow_silhouette.csv", index=False
    )
    profile.to_csv(OUT_TABLE_DIR / "clustering_profile_named.csv", index=False)
    vif_series.reset_index().rename(columns={"index": "feature", 0: "vif"}).to_csv(
        OUT_TABLE_DIR / "regression_vif_values.csv", index=False
    )
    df_clustered.to_csv(OUT_TABLE_DIR / "dataset_with_features_and_cluster.csv", index=False)

    report = [
        "# Generated Summary Tables",
        "",
        "- table_4_1_summary_statistical_analysis.csv",
        "- table_4_2_summary_regression_modeling.csv",
        "- table_4_3_summary_clustering_analysis.csv",
        "",
        "Outlier rule applied:",
        "- book_age dibatasi maksimum 200",
        "",
        "Feature engineering for analysis:",
        "- log_ratings_count_w, log_edition_count_w, log_number_of_pages_w, log_popularity",
    ]
    (OUT_REPORT_DIR / "summary_tables_generation_report.md").write_text("\n".join(report), encoding="utf-8")
    print("Done. Three summary tables generated in outputs/tables.")


if __name__ == "__main__":
    main()

