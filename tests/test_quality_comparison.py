
import pandas as pd
import plotly.graph_objects as go

from src.quality_comparison import (
    quality_metrics,
    compare_datasets,
    improvement_summary,
    comparison_chart,
    comparison_csv
)


original = pd.DataFrame({
    "Name": ["Rahul", "Priya", "Rahul", "Aman"],
    "Age": [22, None, 22, 24],
    "City": ["Jaipur", "Delhi", "Jaipur", None]
})

cleaned = original.drop_duplicates().copy()

cleaned["Age"] = cleaned["Age"].fillna(23)
cleaned["City"] = cleaned["City"].fillna("Unknown")


def test_quality_metrics():

    report = quality_metrics(original)

    assert report["Rows"] == 4
    assert report["Missing Values"] == 2
    assert report["Duplicate Rows"] == 1

    print("Quality metrics passed!")


def test_comparison():

    result = compare_datasets(original, cleaned)

    assert len(result) == 7

    print("Comparison Report:")
    print(result)


def test_improvement():

    result = improvement_summary(original, cleaned)

    assert result["quality_after"] == 100
    assert result["quality_improvement"] > 0
    assert result["missing_reduced"] == 2
    assert result["duplicates_reduced"] == 1

    print("Improvement Summary:")
    print(result)


def test_chart():

    fig = comparison_chart(original, cleaned)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2

    print("Comparison chart passed!")


def test_export():

    result = comparison_csv(original, cleaned)

    assert isinstance(result, bytes)
    assert b"Metric,Before,After,Change" in result

    print("CSV export passed!")


def test_empty_dataset():

    empty = pd.DataFrame()

    result = quality_metrics(empty)

    assert result["Rows"] == 0
    assert result["Quality Score (%)"] == 0

    print("Empty dataset handling passed!")


def test_original_preserved():

    snapshot = original.copy(deep=True)

    compare_datasets(original, cleaned)
    improvement_summary(original, cleaned)
    comparison_chart(original, cleaned)

    pd.testing.assert_frame_equal(original, snapshot)

    print("Original dataset preservation passed!")


def test_quality_decrease():

    result = improvement_summary(cleaned, original)

    assert result["quality_improvement"] < 0

    print("Quality decrease detection passed!")
