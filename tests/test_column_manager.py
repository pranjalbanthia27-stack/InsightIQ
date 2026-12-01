
import pandas as pd

from src.column_manager import (
    rename_column,
    drop_columns,
    reorder_columns,
    convert_data_type
)


def test_column_management():

    df = pd.read_csv("data/advanced_dirty.csv")

    df = rename_column(
        df, "Customer Name", "Name"
    )

    df, report = convert_data_type(
        df, "Joining Date", "datetime"
    )

    assert report["invalid_values"] == 0
    assert pd.api.types.is_datetime64_any_dtype(
        df["Joining Date"]
    )

    print("\nStandardized Dates:")
    print(df["Joining Date"])

    df = drop_columns(df, ["City"])

    df = reorder_columns(df, [
        "Name",
        "Joining Date",
        "Age",
        "Monthly Salary"
    ])

    assert "City" not in df.columns
    assert df.columns[0] == "Name"
    assert len(df.columns) == 4

    print("\nModified Dataset:")
    print(df.to_string(index=False))

    print("\nAll column management tests passed!")


def test_type_conversion():

    df = pd.DataFrame({
        "Number": ["10", "20", "invalid"],
        "Status": ["yes", "no", "unknown"]
    })

    df, report = convert_data_type(
        df, "Number", "numeric"
    )

    assert report["invalid_values"] == 1

    df, report = convert_data_type(
        df, "Status", "boolean"
    )

    assert report["invalid_values"] == 1
    assert str(df["Status"].dtype) == "boolean"

    df, report = convert_data_type(
        df, "Number", "text"
    )

    assert pd.isna(df["Number"].iloc[2])

    print("\nData type conversion tests passed!")
