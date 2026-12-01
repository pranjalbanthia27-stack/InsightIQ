
import pandas as pd
import numpy as np


def get_column_types(df):
    numerical = df.select_dtypes(include=np.number).columns.tolist()
    categorical = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    return {
        "numerical": numerical,
        "categorical": categorical
    }


def generate_kpis(df):
    return {
        "Total Rows": len(df),
        "Total Columns": len(df.columns),
        "Numerical Columns": len(
            get_column_types(df)["numerical"]
        ),
        "Missing Values": int(df.isna().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum())
    }


def numerical_kpis(df, column):
    if column not in get_column_types(df)["numerical"]:
        raise ValueError("Select a numerical column.")

    values = df[column].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if values.empty:
        return {}

    return {
        "Total": round(float(values.sum()), 2),
        "Average": round(float(values.mean()), 2),
        "Median": round(float(values.median()), 2),
        "Minimum": round(float(values.min()), 2),
        "Maximum": round(float(values.max()), 2),
        "Count": len(values)
    }


def group_analysis(df, category, numerical, method="sum"):
    if category not in df.columns:
        raise ValueError("Invalid category column.")

    if numerical not in get_column_types(df)["numerical"]:
        raise ValueError("Invalid numerical column.")

    if method not in ["sum", "mean", "median", "min", "max", "count"]:
        raise ValueError("Invalid aggregation method.")

    result = (
        df.groupby(category, dropna=False, observed=True)[numerical]
        .agg(method)
        .reset_index()
        .sort_values(numerical, ascending=False)
        .reset_index(drop=True)
    )

    return result


def correlation_insights(df, threshold=0.7):
    numerical = df.select_dtypes(include=np.number)
    corr = numerical.corr()
    insights = []

    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            value = corr.iloc[i, j]

            if pd.notna(value) and abs(value) >= threshold:
                insights.append({
                    "Column 1": corr.columns[i],
                    "Column 2": corr.columns[j],
                    "Correlation": round(float(value), 3),
                    "Relationship": (
                        "Positive" if value > 0 else "Negative"
                    )
                })

    return pd.DataFrame(
        insights,
        columns=[
            "Column 1", "Column 2",
            "Correlation", "Relationship"
        ]
    )
