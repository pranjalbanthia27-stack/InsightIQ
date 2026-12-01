
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


CHART_TYPES = [
    "Bar", "Line", "Pie", "Donut",
    "Scatter", "Histogram", "Box", "Area"
]


def empty_chart(message="No suitable data available"):
    fig = go.Figure()

    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False
    )

    return fig


def create_chart(df, chart_type, x=None, y=None,
                 color=None, title=None):

    if chart_type not in CHART_TYPES:
        raise ValueError("Unsupported chart type.")

    if df.empty:
        return empty_chart()

    data = df.copy()

    if x is None or x not in data.columns:
        return empty_chart("Select a valid column.")

    if chart_type not in ["Histogram", "Box"]:
        if y is None or y not in data.columns:
            return empty_chart("Select a valid Y column.")

    if color not in data.columns:
        color = None

    title = title or f"{chart_type} Analysis"

    if chart_type in ["Pie", "Donut"]:

        data[y] = pd.to_numeric(
            data[y], errors="coerce"
        )

        data = data.dropna(subset=[x, y])

        if (
            data.empty
            or (data[y] < 0).any()
            or data[y].sum() <= 0
        ):
            return empty_chart(
                "Pie charts require non-negative values."
            )

        fig = px.pie(
            data, names=x, values=y,
            hole=0.45 if chart_type == "Donut" else 0,
            title=title
        )

    elif chart_type == "Histogram":
        fig = px.histogram(
            data, x=x, color=color, title=title
        )

    elif chart_type == "Box":
        fig = px.box(
            data, x=x, y=y,
            color=color, title=title
        )

    else:
        functions = {
            "Bar": px.bar,
            "Line": px.line,
            "Scatter": px.scatter,
            "Area": px.area
        }

        if chart_type in ["Line", "Area"]:
            data = data.sort_values(x)

        fig = functions[chart_type](
            data, x=x, y=y,
            color=color, title=title
        )

    fig.update_layout(
        template="plotly_white",
        height=450,
        hovermode="closest",
        margin=dict(l=30, r=30, t=60, b=30)
    )

    return fig


def export_chart_html(fig):
    return fig.to_html(
        full_html=True,
        include_plotlyjs=True
    ).encode("utf-8")
