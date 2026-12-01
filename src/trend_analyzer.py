
import pandas as pd
import numpy as np


def trend_analysis(df, date_column, value_column,
                   frequency="Monthly", method="sum",
                   dayfirst=False):

    frequencies = {
        "Daily": "D",
        "Weekly": "W",
        "Monthly": "MS",
        "Yearly": "YS"
    }

    if frequency not in frequencies:
        raise ValueError("Invalid frequency.")

    if method not in ["sum", "mean", "median", "count"]:
        raise ValueError("Invalid aggregation method.")

    if date_column == value_column:
        raise ValueError("Select different columns.")

    data = df[[date_column, value_column]].copy()

    data[date_column] = pd.to_datetime(
        data[date_column],
        format="mixed",
        errors="coerce",
        dayfirst=dayfirst
    )

    data[value_column] = pd.to_numeric(
        data[value_column], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    data = data.dropna()

    if data.empty:
        return pd.DataFrame(
            columns=["Period", "Value", "Growth (%)"]
        )

    result = (
        data.set_index(date_column)[value_column]
        .resample(frequencies[frequency])
        .agg(method)
        .reset_index()
    )

    result.columns = ["Period", "Value"]

    result["Growth (%)"] = (
        result["Value"].pct_change(fill_method=None) * 100
    ).replace([np.inf, -np.inf], np.nan).round(2)

    return result


def trend_summary(trend):
    values = trend["Value"].dropna()

    if len(values) < 2:
        return {
            "Direction": "Insufficient data",
            "Overall Growth (%)": None
        }

    first = float(values.iloc[0])
    last = float(values.iloc[-1])

    growth = (
        round((last - first) / abs(first) * 100, 2)
        if first != 0 else None
    )

    direction = (
        "Increasing" if last > first
        else "Decreasing" if last < first
        else "Stable"
    )

    return {
        "Direction": direction,
        "Overall Growth (%)": growth,
        "Highest Value": float(values.max()),
        "Lowest Value": float(values.min()),
        "Average Value": round(float(values.mean()), 2)
    }


def category_contribution(df, category, value):

    if category == value:
        raise ValueError("Select different columns.")

    data = df[[category, value]].copy()

    data[value] = pd.to_numeric(
        data[value], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    data = data.dropna(subset=[value])

    result = (
        data.groupby(category, dropna=False,
                     observed=True)[value]
        .sum()
        .reset_index()
        .sort_values(value, ascending=False)
        .reset_index(drop=True)
    )

    total = result[value].sum()

    if total > 0 and (result[value] >= 0).all():
        result["Contribution (%)"] = (
            result[value] / total * 100
        ).round(2)
    else:
        result["Contribution (%)"] = np.nan

    return result
