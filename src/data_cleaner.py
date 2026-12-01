
import pandas as pd


def clean_dataset(
    df,
    numeric_method="median",
    categorical_method="unknown",
    remove_duplicates=True
):
    cleaned = df.copy(deep=True)

    report = {
        "original_rows": len(df),
        "original_columns": len(df.columns),
        "missing_before": int(df.isna().sum().sum())
    }

    # Remove completely empty rows and columns
    cleaned = cleaned.dropna(how="all")
    cleaned = cleaned.dropna(axis=1, how="all")

    # Remove extra whitespace
    for col in cleaned.select_dtypes(
        include=["object", "string"]
    ).columns:
        cleaned[col] = cleaned[col].map(
            lambda x: x.strip() if isinstance(x, str) else x
        )
        cleaned[col] = cleaned[col].replace("", pd.NA)

    # Remove duplicate rows
    before = len(cleaned)

    if remove_duplicates:
        cleaned = cleaned.drop_duplicates()

    report["duplicates_removed"] = before - len(cleaned)

    # Handle missing values
    for col in cleaned.columns:

        if pd.api.types.is_numeric_dtype(cleaned[col]):

            if numeric_method == "mean":
                value = cleaned[col].mean()
            elif numeric_method == "median":
                value = cleaned[col].median()
            elif numeric_method == "zero":
                value = 0
            else:
                continue

            if pd.notna(value):
                cleaned[col] = cleaned[col].astype(float)
                cleaned[col] = cleaned[col].fillna(value)

        else:
            if categorical_method == "mode":
                mode = cleaned[col].mode()
                value = mode.iloc[0] if not mode.empty else "Unknown"
            elif categorical_method == "unknown":
                value = "Unknown"
            else:
                continue

            if cleaned[col].isna().any():
                cleaned[col] = cleaned[col].astype(object)
                cleaned[col] = cleaned[col].fillna(value)

    cleaned = cleaned.reset_index(drop=True)

    report["cleaned_rows"] = len(cleaned)
    report["cleaned_columns"] = len(cleaned.columns)
    report["missing_after"] = int(cleaned.isna().sum().sum())

    return cleaned, report
