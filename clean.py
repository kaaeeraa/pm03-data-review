import numpy as np
import pandas as pd


def ensure_min_rows(df: pd.DataFrame, min_rows: int = 1000) -> pd.DataFrame:
    if len(df) >= min_rows:
        return df.copy()

    repeats = (min_rows // len(df)) + 1
    chunks = []
    for idx in range(repeats):
        part = df.copy()
        if "PassengerId" in part.columns:
            part["PassengerId"] = part["PassengerId"] + idx * 100000
        chunks.append(part)
    return pd.concat(chunks, ignore_index=True).iloc[:min_rows]


def clean_segment(
    df: pd.DataFrame,
    min_fare: float | None = None,
    max_fare: float | None = None,
    min_age: float = 0.0,
    max_age: float = 100.0,
) -> pd.DataFrame:
    part = df.copy()

    if min_fare is not None:
        part = part[part["Fare"] >= min_fare]
    if max_fare is not None:
        part = part[part["Fare"] < max_fare]

    part = part.copy()
    age_numeric = pd.to_numeric(part["Age"], errors="coerce")
    fare_numeric = pd.to_numeric(part["Fare"], errors="coerce")

    invalid_age_mask = (age_numeric < min_age) | (age_numeric > max_age)
    age_clean = age_numeric.where(~invalid_age_mask, np.nan)
    age_median = age_clean.median()
    part["Age"] = age_clean.fillna(0.0 if pd.isna(age_median) else float(age_median))

    invalid_fare_mask = fare_numeric < 0.0
    fare_clean = fare_numeric.where(~invalid_fare_mask, np.nan)
    fare_median = fare_clean.median()
    part["Fare"] = fare_clean.fillna(0.0 if pd.isna(fare_median) else float(fare_median))

    part["Sex"] = part["Sex"].fillna("unknown").astype(str)
    part["Pclass"] = pd.to_numeric(part["Pclass"], errors="coerce").fillna(0).astype(int)
    return part


def detect_outliers_iqr(df: pd.DataFrame, column: str) -> dict:
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    anomalies = series[(series < lower_bound) | (series > upper_bound)]
    return {
        "column": column,
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "lower_bound": round(lower_bound, 2),
        "upper_bound": round(upper_bound, 2),
        "anomalies_count": int(len(anomalies)),
        "anomalies_sample": [round(float(x), 2) for x in anomalies.head(5)],
    }


def aggregate_metrics_by_group(df: pd.DataFrame) -> dict:
    grouped = df.groupby(["Sex", "Pclass"], dropna=False).agg(
        rows=("PassengerId", "count"),
        survived_sum=("Survived", "sum"),
        fare_sum=("Fare", "sum"),
        age_sum=("Age", "sum"),
    )

    result: dict = {}
    for (gender, pclass), row in grouped.iterrows():
        total = int(row["rows"])
        key = f"{gender}_class_{int(pclass)}"
        result[key] = {
            "rows": total,
            "survival_rate": round(float(row["survived_sum"]) / total, 4) if total else 0.0,
            "avg_fare": round(float(row["fare_sum"]) / total, 2) if total else 0.0,
            "avg_age": round(float(row["age_sum"]) / total, 2) if total else 0.0,
        }
    return result


def run_analysis(csv_path: str = "dataset_titanic_1500.csv", min_rows: int = 1000, threshold: float = 30.0) -> dict:
    raw_df = pd.read_csv(csv_path)
    expanded_df = ensure_min_rows(raw_df, min_rows=min_rows)

    high_df = clean_segment(expanded_df, min_fare=threshold, max_fare=None)
    std_df = clean_segment(expanded_df, min_fare=None, max_fare=threshold)
    processed_df = pd.concat([high_df, std_df], ignore_index=True)

    fare_report = detect_outliers_iqr(processed_df, "Fare")
    age_report = detect_outliers_iqr(processed_df, "Age")
    grouped_stats = aggregate_metrics_by_group(processed_df)

    return {
        "input_rows": len(raw_df),
        "working_rows": len(expanded_df),
        "processed_rows": len(processed_df),
        "fare_outliers": fare_report,
        "age_outliers": age_report,
        "grouped_stats": grouped_stats,
    }


if __name__ == "__main__":
    output = run_analysis("dataset_titanic_1500.csv", min_rows=30000)
    print("Строк до расширения:", output["input_rows"])
    print("Строк в работе:", output["working_rows"])
    print("Аномалии по Fare:", output["fare_outliers"])
    print("Аномалии по Age:", output["age_outliers"])
    print("Агрегация по группам:")
    for grp, metrics in output["grouped_stats"].items():
        print(f"  {grp}: {metrics}")
