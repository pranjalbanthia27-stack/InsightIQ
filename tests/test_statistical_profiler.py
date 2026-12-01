
import pandas as pd

from src.statistical_profiler import (
    numerical_profile,
    categorical_profile,
    correlation_matrix,
    frequency_distribution,
    dataset_summary
)


def test_numerical_profile():

    df = pd.DataFrame({
        "Age": [20, 25, 30, 35, 40]
    })

    report = numerical_profile(df)

    print("\nNumerical Profile:")
    print(report.to_string(index=False))

    assert report.iloc[0]["Mean"] == 30
    assert report.iloc[0]["Median"] == 30
    assert report.iloc[0]["Minimum"] == 20
    assert report.iloc[0]["Maximum"] == 40
    assert report.iloc[0]["Range"] == 20
    assert report.iloc[0]["IQR"] == 10

    print("\nNumerical profiling passed!")


def test_categorical_profile():

    df = pd.DataFrame({
        "City": ["Jaipur", "Delhi", "Jaipur", "Mumbai"]
    })

    report = categorical_profile(df)

    print("\nCategorical Profile:")
    print(report.to_string(index=False))

    assert report.iloc[0]["Unique Values"] == 3
    assert report.iloc[0]["Most Frequent"] == "Jaipur"
    assert report.iloc[0]["Frequency"] == 2

    print("\nCategorical profiling passed!")


def test_correlation():

    df = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [2, 4, 6, 8, 10]
    })

    result = correlation_matrix(df)

    print("\nCorrelation Matrix:")
    print(result)

    assert result.loc["X", "Y"] == 1.0

    print("\nCorrelation test passed!")


def test_frequency():

    df = pd.DataFrame({
        "City": ["Jaipur", "Delhi", "Jaipur"]
    })

    result = frequency_distribution(df, "City")

    print("\nFrequency Distribution:")
    print(result)

    assert result.iloc[0]["Value"] == "Jaipur"
    assert result.iloc[0]["Frequency"] == 2

    print("\nFrequency test passed!")


def test_dataset_summary():

    df = pd.read_csv("data/advanced_dirty.csv")

    result = dataset_summary(df)

    print("\nDataset Summary:")

    for key, value in result.items():
        print(f"{key}: {value}")

    assert result["Rows"] == 8
    assert result["Columns"] == 5
    assert result["Missing Values"] == 5
    assert result["Duplicate Rows"] == 1

    print("\nDataset summary passed!")


def test_empty_dataset():

    df = pd.DataFrame()

    assert numerical_profile(df).empty
    assert categorical_profile(df).empty
    assert correlation_matrix(df).empty
    assert dataset_summary(df)["Rows"] == 0

    print("\nEmpty dataset test passed!")
