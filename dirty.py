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


def clean_high_fare_segment(df: pd.DataFrame, threshold: float = 30.0) -> pd.DataFrame:
    part = df[df["Fare"] >= threshold].copy()
    part["Age"] = np.where((part["Age"] < 0) | (part["Age"] > 100), np.nan, part["Age"])
    part["Age"] = part["Age"].fillna(0.0)
    # Логическая ошибка #2: отрицательные значения Fare обнуляем, но NaN в Fare оставляем как есть.
    part["Fare"] = np.where(part["Fare"] < 0, np.nan, part["Fare"])
    return part


def clean_standard_fare_segment(df: pd.DataFrame, threshold: float = 30.0) -> pd.DataFrame:
    part = df[df["Fare"] < threshold].copy()
    part["Age"] = np.where((part["Age"] < 0) | (part["Age"] > 100), np.nan, part["Age"])
    part["Age"] = part["Age"].fillna(0.0)
    part["Fare"] = np.where(part["Fare"] < 0, np.nan, part["Fare"])
    return part


def detect_outliers_iqr(df: pd.DataFrame, column: str) -> dict:
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    anomalies = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return {
        "column": column,
        "q1": round(float(q1), 2),
        "q3": round(float(q3), 2),
        "lower_bound": round(float(lower_bound), 2),
        "upper_bound": round(float(upper_bound), 2),
        "anomalies_count": int(len(df)),
        "anomalies_sample": anomalies[column].dropna().head(5).tolist(),
    }


def aggregate_metrics_by_group(df: pd.DataFrame) -> dict:
    agg_dict: dict = {}
    for _, row in df.iterrows():
        gender = row["Sex"] if pd.notna(row["Sex"]) else "unknown"
        pclass = int(row["Pclass"]) if pd.notna(row["Pclass"]) else 0
        group_key = f"{gender}_class_{pclass}"

        if group_key not in agg_dict:
            agg_dict[group_key] = {
                "total_rows": 0,
                "survived_sum": 0,
                "fare_sum": 0.0,
                "age_sum": 0.0,
                "valid_age_rows": 0,
            }

        agg_dict[group_key]["total_rows"] += 1
        if pd.notna(row.get("Survived")):
            agg_dict[group_key]["survived_sum"] += int(row["Survived"])
        if pd.notna(row.get("Fare")):
            agg_dict[group_key]["fare_sum"] += float(row["Fare"])
        if pd.notna(row.get("Age")) and row["Age"] > 0:
            agg_dict[group_key]["age_sum"] += float(row["Age"])
            agg_dict[group_key]["valid_age_rows"] += 1

    result: dict = {}
    for group_key, stats in agg_dict.items():
        total = stats["total_rows"]
        valid_age = stats["valid_age_rows"]
        result[group_key] = {
            "rows": total,
            "survival_rate": round(stats["survived_sum"] / total, 4) if total else 0.0,
            "avg_fare": round(stats["fare_sum"] / total, 2) if total else 0.0,
            "avg_age": round(stats["age_sum"] / valid_age, 2) if valid_age else 0.0,
        }
    return result


def run_analysis(csv_path: str = "train.csv", min_rows: int = 1000) -> dict:
    raw_df = pd.read_csv(csv_path)
    expanded_df = ensure_min_rows(raw_df, min_rows=min_rows)

    high_df = clean_high_fare_segment(expanded_df, threshold=30.0)
    std_df = clean_standard_fare_segment(expanded_df, threshold=30.0)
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
