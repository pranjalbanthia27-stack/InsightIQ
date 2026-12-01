
import pandas as pd

from src.data_quality import (
    assess_data_quality,
    column_quality_report
)


def test_data_quality():

    df = pd.read_csv("data/advanced_dirty.csv")

    report = assess_data_quality(df)

    print("\nDataset Quality Report:")

    for key, value in report.items():
        print(f"{key}: {value}")

    assert report["rows"] == 8
    assert report["columns"] == 5
    assert report["missing_values"] == 5
    assert report["duplicate_rows"] == 1
    assert report["quality_score"] == 87.5

    print("\nColumn Quality Report:")
    print(column_quality_report(df))

    print("\nData quality test passed!")


def test_clean_dataset():

    df = pd.DataFrame({
        "Age": [21, 22, 23],
        "City": ["Jaipur", "Delhi", "Mumbai"]
    })

    report = assess_data_quality(df)

    assert report["quality_score"] == 100
    assert report["missing_values"] == 0
    assert report["duplicate_rows"] == 0

    print("\nClean dataset test passed!")


def test_empty_dataset():

    df = pd.DataFrame()

    report = assess_data_quality(df)

    assert report["quality_score"] == 0
    assert report["quality_status"] == "Empty Dataset"

    print("\nEmpty dataset test passed!")


def test_column_detection():

    df = pd.DataFrame({
        "Empty": [None, None, None],
        "Constant": [10, 10, 10],
        "Variable": [1, 2, 3]
    })

    report = assess_data_quality(df)

    assert "Empty" in report["empty_columns"]
    assert "Constant" in report["constant_columns"]

    print("\nColumn detection test passed!")
