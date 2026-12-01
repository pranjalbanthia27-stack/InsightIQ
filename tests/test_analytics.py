
import pandas as pd

from src.analytics import (
    get_column_types,
    generate_kpis,
    numerical_kpis,
    group_analysis,
    correlation_insights
)


df = pd.DataFrame({
    "City": ["Jaipur", "Delhi", "Jaipur", "Mumbai"],
    "Sales": [100, 200, 300, 400],
    "Profit": [10, 20, 30, 40]
})


def test_column_types():
    result = get_column_types(df)
    assert "Sales" in result["numerical"]
    assert "City" in result["categorical"]
    print("Column identification passed!")


def test_kpis():
    result = generate_kpis(df)
    print(result)
    assert result["Total Rows"] == 4
    assert result["Total Columns"] == 3


def test_numerical_kpis():
    result = numerical_kpis(df, "Sales")
    print(result)
    assert result["Total"] == 1000
    assert result["Average"] == 250


def test_group_analysis():
    result = group_analysis(df, "City", "Sales")
    print(result)
    jaipur = result.loc[result["City"] == "Jaipur", "Sales"]
    assert jaipur.iloc[0] == 400


def test_correlation():
    result = correlation_insights(df)
    print(result)
    assert len(result) == 1
    assert result.iloc[0]["Correlation"] == 1.0


def test_empty_dataset():
    empty = pd.DataFrame()
    assert generate_kpis(empty)["Total Rows"] == 0
    assert correlation_insights(empty).empty


def test_original_preserved():
    original = df.copy(deep=True)
    generate_kpis(df)
    numerical_kpis(df, "Sales")
    group_analysis(df, "City", "Sales")
    correlation_insights(df)
    pd.testing.assert_frame_equal(df, original)
