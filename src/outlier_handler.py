
import pandas as pd
import numpy as np


def detect_outliers(df, column, method="IQR"):

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError("Select a numerical column.")

    s = df[column]
    valid = s.dropna()

    if valid.empty or not np.isfinite(valid).all():
        raise ValueError("Column must contain finite numerical values.")

    if method == "IQR":
        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

    elif method == "Z-score":
        mean = valid.mean()
        std = valid.std(ddof=0)

        lower = mean - 3 * std
        upper = mean + 3 * std

    else:
        raise ValueError("Invalid detection method.")

    mask = ((s < lower) | (s > upper)).fillna(False)

    report = {
        "column": column,
        "method": method,
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "outlier_count": int(mask.sum()),
        "outlier_percentage": round(
            mask.sum() / len(valid) * 100, 2
        )
    }

    return mask, report


def treat_outliers(df, column, method="IQR",
                   treatment="Detect only"):

    result = df.copy()
    mask, report = detect_outliers(
        result, column, method
    )

    if treatment == "Remove":
        result = result.loc[~mask].copy()

    elif treatment == "Cap":
        result[column] = result[column].astype(float)
        result[column] = result[column].clip(
            report["lower_bound"],
            report["upper_bound"]
        )

    elif treatment == "Median":
        median = result.loc[~mask, column].median()

        if pd.isna(median):
            raise ValueError("No valid median available.")

        result[column] = result[column].astype(float)
        result.loc[mask, column] = median

    elif treatment != "Detect only":
        raise ValueError("Invalid treatment method.")

    report["treatment"] = treatment
    report["remaining_rows"] = len(result)

    return result.reset_index(drop=True), report
