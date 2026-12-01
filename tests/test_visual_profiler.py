
import pandas as pd
import plotly.graph_objects as go

from src.visual_profiler import (
    missing_values_chart,
    correlation_heatmap,
    histogram_chart,
    boxplot_chart,
    categorical_chart,
    scatter_chart
)


df = pd.DataFrame({
    "Age": [22, 24, 25, 26, None],
    "Salary": [25000, 30000, 35000, 40000, 500000],
    "City": ["Jaipur", "Delhi", "Jaipur", "Mumbai", None]
})


def test_missing_values():

    fig = missing_values_chart(df)

    assert isinstance(fig, go.Figure)
    assert sum(fig.data[0].y) == 2

    print("Missing value chart passed!")


def test_correlation():

    fig = correlation_heatmap(df)

    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "heatmap"

    print("Correlation heatmap passed!")


def test_histogram():

    fig = histogram_chart(df, "Age")

    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "histogram"

    print("Histogram passed!")


def test_boxplot():

    fig = boxplot_chart(df, "Salary")

    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "box"

    print("Box plot passed!")


def test_categorical():

    fig = categorical_chart(df, "City")

    assert isinstance(fig, go.Figure)
    assert sum(fig.data[0].x) == 4

    print("Categorical chart passed!")


def test_scatter():

    fig = scatter_chart(df, "Age", "Salary")

    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].x) == 4

    print("Scatter plot passed!")


def test_empty_dataset():

    empty = pd.DataFrame()

    assert isinstance(
        missing_values_chart(empty), go.Figure
    )

    assert isinstance(
        correlation_heatmap(empty), go.Figure
    )

    print("Empty dataset handling passed!")
