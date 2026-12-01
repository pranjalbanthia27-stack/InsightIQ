
import pandas as pd

from src.advanced_cleaner import (
    standardize_columns,
    normalize_missing,
    fill_column,
    remove_duplicates,
    standardize_text,
    find_replace,
    add_missing_indicator
)


def test_advanced_cleaning():
    original = pd.read_csv(
        "data/advanced_dirty.csv",
        keep_default_na=False
    )

    df = standardize_columns(original)
    df = normalize_missing(df)

    df["age"] = pd.to_numeric(df["age"])
    df["monthly_salary"] = pd.to_numeric(
        df["monthly_salary"]
    )

    df = remove_duplicates(df)
    df = add_missing_indicator(df, "age")
    df = fill_column(df, "age", "median")
    df = fill_column(df, "monthly_salary", "median")
    df = fill_column(df, "city", "unknown")
    df = standardize_text(df, "city", "titlecase")
    df = find_replace(df, "city", "Unknown", "Not Provided")

    assert len(original) == 8
    assert len(df) == 7
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0
    assert df["age_was_missing"].sum() == 2
    assert "customer_name" in df.columns
    assert "Not Provided" in df["city"].values

    print("\nCleaned Dataset:\n")
    print(df.to_string(index=False))

    print("\nAll advanced cleaning tests passed!")
