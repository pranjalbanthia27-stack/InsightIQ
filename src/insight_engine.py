
import pandas as pd
import numpy as np

from src.analytics import (
    get_column_types,
    correlation_insights
)


def generate_insights(df):
    insights = []

    def add(category, message):
        insights.append({
            "Category": category,
            "Insight": message
        })

    if df.empty:
        add("Dataset", "The dataset is empty.")
        return pd.DataFrame(insights)

    add(
        "Dataset",
        f"Dataset contains {len(df)} rows "
        f"and {len(df.columns)} columns."
    )

    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())

    if missing:
        add("Data Quality",
            f"Dataset contains {missing} missing values.")

    if duplicates:
        add("Data Quality",
            f"Dataset contains {duplicates} duplicate rows.")

    types = get_column_types(df)

    # Numerical insights
    for col in types["numerical"]:
        values = df[col].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if values.empty:
            continue

        add("Numerical",
            f"Average {col}: {values.mean():.2f}.")

        add("Numerical",
            f"{col} ranges from {values.min():.2f} "
            f"to {values.max():.2f}.")

        # Outlier detection using IQR
        if len(values) >= 4:
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            count = int(
                ((values < lower) |
                 (values > upper)).sum()
            )

            if count:
                add("Outlier",
                    f"{col} contains {count} "
                    "potential outliers.")

    # Categorical insights
    for col in types["categorical"]:
        counts = df[col].value_counts()

        if not counts.empty:
            top = counts.index[0]
            frequency = int(counts.iloc[0])

            add("Categorical",
                f"{top} is a most frequent value "
                f"in {col}, appearing {frequency} times.")

    # Correlation insights
    correlations = correlation_insights(df)

    for _, row in correlations.iterrows():
        add(
            "Correlation",
            f"{row['Column 1']} and {row['Column 2']} "
            f"have a strong "
            f"{row['Relationship'].lower()} correlation "
            f"(r = {row['Correlation']})."
        )

    return pd.DataFrame(insights)
