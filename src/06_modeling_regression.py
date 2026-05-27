#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "books_final.csv"
TABLE_DIR = ROOT / "outputs" / "tables"
REPORT_DIR = ROOT / "outputs" / "reports"


def evaluate(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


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
    categorical_features = ["subject", "primary_language", "ebook_access", "publish_decade"]
    target_col = "edition_count"

    used_num = [c for c in numeric_features if c in df.columns]
    used_cat = [c for c in categorical_features if c in df.columns]
    used_cols = used_num + used_cat + [target_col]
    data = df[used_cols].copy()
    data[target_col] = pd.to_numeric(data[target_col], errors="coerce")
    data = data.dropna(subset=[target_col])

    X = data[used_num + used_cat]
    y = data[target_col]
    y_log = np.log1p(y)

    X_train, X_test, y_train, y_test, ylog_train, ylog_test = train_test_split(
        X, y, y_log, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), used_num),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                used_cat,
            ),
        ]
    )

    model_raw = Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())])
    model_raw.fit(X_train, y_train)
    pred_raw = model_raw.predict(X_test)
    metrics_raw = evaluate(y_test, pred_raw)

    model_log = Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())])
    model_log.fit(X_train, ylog_train)
    pred_log = model_log.predict(X_test)
    pred_log_back = np.expm1(pred_log)
    metrics_log = evaluate(y_test, pred_log_back)

    metrics_df = pd.DataFrame(
        [
            {"model_variant": "linear_raw_target", **metrics_raw},
            {"model_variant": "linear_log1p_target", **metrics_log},
        ]
    )
    metrics_df.to_csv(TABLE_DIR / "regression_metrics.csv", index=False)

    best_variant = "linear_log1p_target" if metrics_log["rmse"] < metrics_raw["rmse"] else "linear_raw_target"
    best_model = model_log if best_variant == "linear_log1p_target" else model_raw

    pre = best_model.named_steps["preprocessor"]
    num_names = pre.transformers_[0][2]
    cat_names = (
        pre.transformers_[1][1].named_steps["encoder"].get_feature_names_out(pre.transformers_[1][2]).tolist()
        if used_cat
        else []
    )
    feature_names = list(num_names) + list(cat_names)
    coefs = best_model.named_steps["model"].coef_
    coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coefs})
    coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coefficient", ascending=False)
    coef_df.to_csv(TABLE_DIR / "regression_coefficients.csv", index=False)

    report_lines = [
        "# Regression Report",
        "",
        "## Model Metrics",
        f"- Raw target: R2={metrics_raw['r2']:.3f}, MAE={metrics_raw['mae']:.3f}, RMSE={metrics_raw['rmse']:.3f}",
        f"- Log target (back-transformed): R2={metrics_log['r2']:.3f}, MAE={metrics_log['mae']:.3f}, RMSE={metrics_log['rmse']:.3f}",
        f"- Selected variant: {best_variant}",
        "",
        "## Top Coefficients (abs)",
    ]
    for _, row in coef_df.head(10).iterrows():
        report_lines.append(f"- {row['feature']}: {row['coefficient']:.4f}")

    (REPORT_DIR / "regression_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("Regression modeling completed.")


if __name__ == "__main__":
    main()
