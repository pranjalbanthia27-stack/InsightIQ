
import pandas as pd


def rename_column(df, old_name, new_name):
    new_name = new_name.strip()

    if old_name not in df.columns:
        raise ValueError("Column not found.")

    if not new_name:
        raise ValueError("Column name cannot be empty.")

    if new_name in df.columns and new_name != old_name:
        raise ValueError("Column name already exists.")

    return df.rename(columns={old_name: new_name})


def drop_columns(df, columns):
    result = df.drop(columns=columns)

    if result.shape[1] == 0:
        raise ValueError("At least one column must remain.")

    return result


def reorder_columns(df, columns):
    if (
        len(columns) != len(df.columns)
        or set(columns) != set(df.columns)
    ):
        raise ValueError("Select every column exactly once.")

    return df.loc[:, columns].copy()


def convert_data_type(
    df, column, target_type, dayfirst=True
):
    result = df.copy()
    series = result[column]

    if target_type == "numeric":
        converted = pd.to_numeric(
            series, errors="coerce"
        )

    elif target_type == "text":
        converted = series.astype("string")

    elif target_type == "datetime":
        text = series.astype("string").str.strip()

        iso = text.str.fullmatch(
            r"\d{4}-\d{2}-\d{2}", na=False
        )

        converted = pd.to_datetime(
            text.where(~iso),
            format="mixed",
            dayfirst=dayfirst,
            errors="coerce"
        )

        converted.loc[iso] = pd.to_datetime(
            text.loc[iso],
            format="%Y-%m-%d",
            errors="coerce"
        )


    elif target_type == "boolean":
        mapping = {
            "true": True,
            "false": False,
            "yes": True,
            "no": False,
            "1": True,
            "0": False,
            "1.0": True,
            "0.0": False
        }

        converted = (
            series.astype("string")
            .str.strip()
            .str.lower()
            .map(mapping)
            .astype("boolean")
        )

    else:
        raise ValueError("Unsupported data type.")

    invalid = int(
        (series.notna() & converted.isna()).sum()
    )

    result[column] = converted

    report = {
        "column": column,
        "original_type": str(series.dtype),
        "new_type": str(converted.dtype),
        "invalid_values": invalid
    }

    return result, report
