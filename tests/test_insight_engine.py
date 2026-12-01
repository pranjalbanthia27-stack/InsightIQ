
import pandas as pd
from src.insight_engine import generate_insights


df = pd.DataFrame({
    "City": ["Jaipur", "Delhi", "Jaipur",
             "Mumbai", "Jaipur"],
    "Sales": [100, 200, 300, 400, 500],
    "Profit": [10, 20, 30, 40, 50]
})


def test_insights():
    result = generate_insights(df)
    print(result.to_string(index=False))
    assert not result.empty


def test_numerical():
    result = generate_insights(df)
    assert "Numerical" in result["Category"].values


def test_categorical():
    result = generate_insights(df)
    assert "Categorical" in result["Category"].values


def test_correlation():
    result = generate_insights(df)
    assert "Correlation" in result["Category"].values


def test_data_quality():
    dirty = pd.DataFrame({"A": [1, 1, None]})
    result = generate_insights(dirty)
    assert "Data Quality" in result["Category"].values


def test_outliers():
    data = pd.DataFrame({"Salary": [10, 11, 12, 13, 1000]})
    result = generate_insights(data)
    assert "Outlier" in result["Category"].values


def test_empty_dataset():
    result = generate_insights(pd.DataFrame())
    assert "empty" in result.iloc[0]["Insight"]


def test_original_preserved():
    original = df.copy(deep=True)
    generate_insights(df)
    pd.testing.assert_frame_equal(df, original)
