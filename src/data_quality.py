
import pandas as pd


def assess_data_quality(df):

    rows, columns = df.shape
    total_cells = rows * columns

    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum()) if columns else 0

    completeness = (
        (1 - missing / total_cells) * 100
        if total_cells else 0
    )

    uniqueness = (
        (1 - duplicates / rows) * 100
        if rows and columns else 0
    )

    score = round(
        0.7 * completeness + 0.3 * uniqueness, 2
    )

    if not total_cells:
        status = "Empty Dataset"
    elif score >= 95:
        status = "Excellent"
    elif score >= 80:
        status = "Good"
    elif score >= 60:
        status = "Fair"
    else:
        status = "Poor"

    empty_columns = [
        col for col in df.columns
        if rows and df[col].isna().all()
    ]

    constant_columns = [
        col for col in df.columns
        if df[col].nunique(dropna=True) == 1
    ]

    return {
        "rows": rows,
        "columns": columns,
        "total_cells": total_cells,
        "missing_values": missing,
        "duplicate_rows": duplicates,
        "missing_percentage": round(
            missing / total_cells * 100, 2
        ) if total_cells else 0,
        "duplicate_percentage": round(
            duplicates / rows * 100, 2
        ) if rows else 0,
        "completeness": round(completeness, 2),
        "uniqueness": round(uniqueness, 2),
        "quality_score": score,
        "quality_status": status,
        "empty_columns": empty_columns,
        "constant_columns": constant_columns
    }


def column_quality_report(df):

    report = []

    for col in df.columns:

        missing = int(df[col].isna().sum())

        report.append({
            "Column": col,
            "Data Type": str(df[col].dtype),
            "Missing Values": missing,
            "Missing (%)": round(
                missing / len(df) * 100, 2
            ) if len(df) else 0,
            "Unique Values": df[col].nunique(),
            "Non-Null Values": df[col].count(),
            "Constant Column": (
                df[col].nunique() == 1
            )
        })

    return pd.DataFrame(report)
