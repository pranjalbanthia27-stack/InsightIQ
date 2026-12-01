
import re
import pandas as pd


def standardize_columns(df):
    result = df.copy()
    names = []
    used = set()

    for col in result.columns:
        base = re.sub(
            r"[^a-z0-9]+", "_",
            str(col).strip().lower()
        ).strip("_") or "column"

        name = base
        count = 2

        while name in used:
            name = f"{base}_{count}"
            count += 1

        used.add(name)
        names.append(name)

    result.columns = names
    return result


def normalize_missing(df, placeholders=None):
    result = df.copy()

    if placeholders is None:
        placeholders = ["", "null", "none", "n/a", "nan"]

    tokens = {str(x).strip().lower() for x in placeholders}

    for col in result.select_dtypes(
        include=["object", "string"]
    ).columns:
        result[col] = result[col].map(
            lambda x: pd.NA
            if isinstance(x, str)
            and x.strip().lower() in tokens
            else x.strip() if isinstance(x, str)
            else x
        )

    return result


def fill_column(df, column, method, value=None):
    result = df.copy()
    series = result[column]

    if method == "drop":
        return result.dropna(subset=[column]).reset_index(drop=True)

    if method == "skip":
        return result

    if method in ["mean", "median"]:
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError("Select a numerical column.")

        if pd.api.types.is_bool_dtype(series):
            raise ValueError("Boolean columns are not supported.")

        value = (
            series.mean()
            if method == "mean"
            else series.median()
        )

        if pd.isna(value):
            raise ValueError("No valid values available.")

        series = series.astype(float)

    elif method == "mode":
        modes = series.mode()

        if modes.empty:
            raise ValueError("No mode available.")

        value = modes.iloc[0]

    elif method == "zero":
        value = 0

    elif method == "unknown":
        value = "Unknown"
        series = series.astype(object)

    elif method == "custom":
        if value is None:
            raise ValueError("Enter a replacement value.")

    else:
        raise ValueError("Invalid cleaning method.")

    result[column] = series.fillna(value)
    return result


def remove_duplicates(df, columns=None, keep="first"):
    return df.drop_duplicates(
        subset=columns or None,
        keep=keep
    ).reset_index(drop=True)


def standardize_text(df, column, method):
    result = df.copy()

    operations = {
        "lowercase": str.lower,
        "uppercase": str.upper,
        "titlecase": str.title,
        "trim": str.strip
    }

    if method not in operations:
        raise ValueError("Invalid text operation.")

    result[column] = result[column].map(
        lambda x: operations[method](x)
        if isinstance(x, str) else x
    )

    return result


def find_replace(df, column, old_value, new_value):
    result = df.copy()

    result[column] = result[column].replace(
        old_value, new_value
    )

    return result


def add_missing_indicator(df, column):
    result = df.copy()
    name = f"{column}_was_missing"

    if name in result.columns:
        raise ValueError("Indicator already exists.")

    result[name] = result[column].isna().astype(int)

    return result
