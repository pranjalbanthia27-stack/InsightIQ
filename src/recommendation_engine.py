
import pandas as pd
from src.data_quality import assess_data_quality


def generate_recommendations(df):

    recommendations = []

    def add(priority, column, issue, suggestion):
        recommendations.append({
            "Priority": priority,
            "Column": column,
            "Issue": issue,
            "Recommendation": suggestion
        })

    if df.empty:
        add("High", "Dataset", "Empty dataset",
            "Upload a dataset containing records.")
        return pd.DataFrame(recommendations)

    quality = assess_data_quality(df)

    if quality["duplicate_rows"] > 0:
        add(
            "High", "Dataset",
            f'{quality["duplicate_rows"]} duplicate rows',
            "Review and remove unnecessary duplicates."
        )

    for col in df.columns:

        series = df[col]
        missing = series.isna().sum()
        missing_pct = missing / len(df) * 100
        unique = series.nunique()

        if missing_pct == 100:
            add("High", col, "Completely empty column",
                "Consider dropping this column.")
            continue

        numeric = pd.api.types.is_numeric_dtype(series)
        numeric = numeric and not pd.api.types.is_bool_dtype(series)

        if missing > 0:

            priority = "High" if missing_pct >= 20 else "Medium"

            if numeric:
                suggestion = "Consider mean or median imputation."
            else:
                suggestion = "Consider mode or custom replacement."

            add(
                priority, col,
                f"{missing_pct:.1f}% missing values",
                suggestion
            )

        if unique == 1:
            add("Low", col, "Constant column",
                "Review whether this feature is necessary.")

        if numeric and unique > 1:

            values = series.dropna()

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outliers = (
                (values < lower) |
                (values > upper)
            ).sum()

            if outliers > 0:
                add(
                    "Medium", col,
                    f"{outliers} potential outliers",
                    "Review using IQR, capping or median replacement."
                )

        elif not numeric:

            if len(series.dropna()) >= 20:
                ratio = unique / series.count()

                if ratio >= 0.9:
                    add(
                        "Low", col,
                        "High cardinality",
                        "Check whether this is an identifier."
                    )

            if (
                pd.api.types.is_string_dtype(series)
                or pd.api.types.is_object_dtype(series)
            ):

                text = series.dropna().astype(str)
                trimmed = text.str.strip()

                if (text != trimmed).any():
                    add(
                        "Medium", col,
                        "Extra whitespace",
                        "Trim leading and trailing spaces."
                    )

                if trimmed.nunique() > trimmed.str.lower().nunique():
                    add(
                        "Medium", col,
                        "Inconsistent text case",
                        "Standardize capitalization where appropriate."
                    )

    if not recommendations:
        add(
            "Info", "Dataset",
            "No detected quality issues",
            "Proceed with statistical profiling."
        )

    priority_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2,
        "Info": 3
    }

    result = pd.DataFrame(recommendations)

    return result.sort_values(
        "Priority",
        key=lambda x: x.map(priority_order),
        kind="stable"
    ).reset_index(drop=True)
