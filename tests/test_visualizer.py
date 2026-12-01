
import pandas as pd
import pytest
import plotly.graph_objects as go

from src.visualizer import (
    create_chart,
    export_chart_html,
    CHART_TYPES
)


df = pd.DataFrame({
    "City": ["Jaipur", "Delhi", "Mumbai"],
    "Sales": [400, 200, 400],
    "Profit": [40, 20, 50]
})


@pytest.mark.parametrize("chart_type", CHART_TYPES)
def test_chart_types(chart_type):

    fig = create_chart(
        df, chart_type, "City", "Sales"
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0

    print(f"{chart_type} chart passed!")


def test_empty_dataset():
    fig = create_chart(
        df.iloc[:0], "Bar", "City", "Sales"
    )
    assert len(fig.data) == 0


def test_invalid_column():
    fig = create_chart(
        df, "Bar", "Invalid", "Sales"
    )
    assert len(fig.data) == 0


def test_invalid_chart():
    with pytest.raises(ValueError):
        create_chart(df, "Invalid", "City", "Sales")


def test_negative_pie():
    data = df.copy()
    data["Sales"] = [-100, 200, 300]

    fig = create_chart(
        data, "Pie", "City", "Sales"
    )

    assert len(fig.data) == 0


def test_html_export():
    fig = create_chart(
        df, "Bar", "City", "Sales"
    )

    result = export_chart_html(fig)

    assert isinstance(result, bytes)
    assert b"<html>" in result

    print("HTML export passed!")


def test_original_preserved():
    original = df.copy(deep=True)

    create_chart(df, "Bar", "City", "Sales")

    pd.testing.assert_frame_equal(df, original)
