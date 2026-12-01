
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.statistical_profiler import correlation_matrix


def empty_chart(message="No suitable data available"):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5, y=0.5,
        xref="paper", yref="paper",
        showarrow=False
    )
    return fig


def missing_values_chart(df):

    if df.empty:
        return empty_chart()

    missing = df.isna().sum()

    data = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values,
        "Percentage": missing.values / len(df) * 100
    })

    return px.bar(
        data,
        x="Column",
        y="Missing Values",
        color="Percentage",
        title="Missing Value Analysis",
        color_continuous_scale="Oranges"
    )


def correlation_heatmap(df, method="pearson"):

    corr = correlation_matrix(df, method)

    if corr.empty:
        return empty_chart("No numerical columns available")

    return px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"{method.title()} Correlation Heatmap"
    )


def histogram_chart(df, column, bins=20):

    data = df[column].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if data.empty:
        return empty_chart()

    return px.histogram(
        x=data,
        nbins=bins,
        marginal="rug",
        labels={"x": column},
        title=f"Distribution of {column}"
    )


def boxplot_chart(df, column):

    data = df[column].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if data.empty:
        return empty_chart()

    return px.box(
        y=data,
        points="outliers",
        labels={"y": column},
        title=f"Box Plot of {column}"
    )


def categorical_chart(df, column, top_n=10):

    counts = df[column].value_counts().head(top_n)

    if counts.empty:
        return empty_chart()

    data = pd.DataFrame({
        "Category": counts.index.astype(str),
        "Frequency": counts.values
    })

    return px.bar(
        data,
        x="Frequency",
        y="Category",
        orientation="h",
        color="Frequency",
        title=f"Category Distribution: {column}",
        color_continuous_scale="Purples"
    )


def scatter_chart(df, x_column, y_column):

    data = df[[x_column, y_column]].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if data.empty:
        return empty_chart()

    return px.scatter(
        data,
        x=x_column,
        y=y_column,
        opacity=0.7,
        title=f"{x_column} vs {y_column}"
    )
