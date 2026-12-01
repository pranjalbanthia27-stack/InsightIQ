
import pandas as pd

from src.trend_analyzer import (
    trend_analysis,
    trend_summary,
    category_contribution
)


df = pd.DataFrame({
    "Date": [
        "2026-01-01",
        "2026-02-01",
        "2026-03-01",
        "2026-04-01"
    ],
    "City": ["Jaipur", "Delhi", "Jaipur", "Mumbai"],
    "Sales": [100, 200, 300, 400]
})


def test_monthly_trend():
    result = trend_analysis(df, "Date", "Sales")
    print(result)
    assert len(result) == 4
    assert result["Value"].sum() == 1000


def test_growth():
    result = trend_analysis(df, "Date", "Sales")
    assert result.iloc[1]["Growth (%)"] == 100


def test_trend_summary():
    result = trend_analysis(df, "Date", "Sales")
    summary = trend_summary(result)
    print(summary)
    assert summary["Direction"] == "Increasing"
    assert summary["Overall Growth (%)"] == 300


def test_yearly_trend():
    result = trend_analysis(
        df, "Date", "Sales", "Yearly"
    )
    assert len(result) == 1
    assert result.iloc[0]["Value"] == 1000


def test_category_contribution():
    result = category_contribution(df, "City", "Sales")
    print(result)
    assert abs(result["Contribution (%)"].sum() - 100) < 0.01


def test_invalid_dates():
    data = pd.DataFrame({
        "Date": ["invalid", "2026-01-01"],
        "Sales": [100, 200]
    })
    result = trend_analysis(data, "Date", "Sales")
    assert result["Value"].sum() == 200


def test_empty_dataset():
    result = trend_analysis(
        df.iloc[:0], "Date", "Sales"
    )
    assert result.empty


def test_zero_growth_base():
    data = df.copy()
    data["Sales"] = [0, 200, 300, 400]
    result = trend_analysis(data, "Date", "Sales")
    assert pd.isna(result.iloc[1]["Growth (%)"])


def test_original_preserved():
    original = df.copy(deep=True)
    trend_analysis(df, "Date", "Sales")
    category_contribution(df, "City", "Sales")
    pd.testing.assert_frame_equal(df, original)
