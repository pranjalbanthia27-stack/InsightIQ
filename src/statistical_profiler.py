
import pandas as pd
import numpy as np


def numerical_profile(df):

    report = []

    numerical = df.select_dtypes(include="number")

    for col in numerical.columns:

        s = numerical[col].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        mode = s.mode()

        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)

        report.append({
            "Column": col,
            "Count": len(s),
            "Missing": int(df[col].isna().sum()),
            "Mean": s.mean(),
            "Median": s.median(),
            "Mode": mode.iloc[0] if not mode.empty else np.nan,
            "Minimum": s.min(),
            "Maximum": s.max(),
            "Range": s.max() - s.min(),
            "Std Dev": s.std(),
            "Variance": s.var(),
            "Q1": q1,
            "Q3": q3,
            "IQR": q3 - q1,
            "Skewness": s.skew(),
            "Kurtosis": s.kurt(),
            "Unique Values": s.nunique()
        })

    return pd.DataFrame(report).round(4)


def categorical_profile(df):

    report = []

    categorical = df.select_dtypes(
        exclude="number"
    )

    for col in categorical.columns:

        s = categorical[col]
        counts = s.value_counts(dropna=True)

        top = counts.index[0] if not counts.empty else None
        frequency = int(counts.iloc[0]) if not counts.empty else 0

        report.append({
            "Column": col,
            "Data Type": str(s.dtype),
            "Count": int(s.count()),
            "Missing": int(s.isna().sum()),
            "Unique Values": s.nunique(),
            "Most Frequent": top,
            "Frequency": frequency,
            "Cardinality (%)": round(
                s.nunique() / s.count() * 100, 2
            ) if s.count() else 0
        })

    return pd.DataFrame(report)


def correlation_matrix(df, method="pearson"):

    numerical = df.select_dtypes(include="number")

    numerical = numerical.replace(
        [np.inf, -np.inf], np.nan
    )

    return numerical.corr(method=method).round(4)


def frequency_distribution(df, column, top_n=10):

    counts = df[column].value_counts(
        dropna=False
    ).head(top_n)

    result = counts.rename_axis(
        "Value"
    ).reset_index(name="Frequency")

    result["Percentage"] = (
        result["Frequency"] / len(df) * 100
    ).round(2) if len(df) else 0

    return result


def dataset_summary(df):

    return {
        "Rows": len(df),
        "Columns": len(df.columns),
        "Numerical Columns": len(
            df.select_dtypes(include="number").columns
        ),
        "Non-Numerical Columns": len(
            df.select_dtypes(exclude="number").columns
        ),
        "Missing Values": int(df.isna().sum().sum()),
        "Duplicate Rows": int(
            df.duplicated().sum()
        ) if len(df.columns) else 0,
        "Memory Usage (KB)": round(
            df.memory_usage(deep=True).sum() / 1024, 2
        )
    }
