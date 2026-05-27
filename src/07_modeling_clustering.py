#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "books_final.csv"
TABLE_DIR = ROOT / "outputs" / "tables"
REPORT_DIR = ROOT / "outputs" / "reports"


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    features = [
        "book_age",
        "ratings_average",
        "engagement_score",
        "edition_count",
        "number_of_pages",
    ]
    used_features = [c for c in features if c in df.columns]
    X = df[used_features].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([float("inf"), float("-inf")], pd.NA)

    # Clip extreme values to reduce dominance of anomalous metadata values.
    for col in used_features:
        q1 = X[col].quantile(0.01)
        q99 = X[col].quantile(0.99)
        X[col] = X[col].clip(lower=q1, upper=q99)

    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep.fit_transform(X)

    k_metrics = []
    best_k = None
    best_score = -1.0
    best_dbi = None

    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        dbi = davies_bouldin_score(X_scaled, labels)
        k_metrics.append({"k": k, "silhouette_score": float(sil), "davies_bouldin_index": float(dbi)})
        if sil > best_score or (sil == best_score and (best_dbi is None or dbi < best_dbi)):
            best_k = k
            best_score = sil
            best_dbi = dbi

    metrics_df = pd.DataFrame(k_metrics)
    metrics_df.to_csv(TABLE_DIR / "clustering_k_metrics.csv", index=False)

    best_model = KMeans(n_clusters=int(best_k), random_state=42, n_init=10)
    final_labels = best_model.fit_predict(X_scaled)
    df_out = df.copy()
    df_out["cluster"] = final_labels
    df_out.to_csv(TABLE_DIR / "clustered_books.csv", index=False)

    profile = df_out.groupby("cluster")[used_features].mean().reset_index()
    profile["cluster_size"] = df_out["cluster"].value_counts().sort_index().values
    profile.to_csv(TABLE_DIR / "clustering_cluster_profiles.csv", index=False)

    report_lines = [
        "# Clustering Report",
        "",
        f"- Selected K: {best_k}",
        f"- Best silhouette score: {best_score:.3f}",
        f"- Best Davies-Bouldin index: {best_dbi:.3f}",
        "",
        "## Cluster Sizes",
    ]
    for c, cnt in df_out["cluster"].value_counts().sort_index().items():
        report_lines.append(f"- Cluster {c}: {cnt} books")

    (REPORT_DIR / "clustering_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("Clustering modeling completed.")


if __name__ == "__main__":
    main()
