
import streamlit as st
import plotly.express as px

from src.analytics import (
    generate_kpis,
    numerical_kpis,
    group_analysis,
    correlation_insights
)

from src.insight_engine import generate_insights

from src.trend_analyzer import (
    trend_analysis,
    trend_summary,
    category_contribution
)

from src.visualizer import (
    create_chart,
    export_chart_html,
    CHART_TYPES
)


def download_report(data, filename, key):
    st.download_button(
        "Download Report",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key
    )


def show_metrics(metrics):
    items = list(metrics.items())

    for i in range(0, len(items), 4):
        cols = st.columns(4)

        for col, (label, value) in zip(
            cols, items[i:i + 4]
        ):
            col.metric(label, value)


def render_analytics_dashboard(df):

    st.header("Interactive Analytics Dashboard")

    if df.empty:
        st.warning("No data available for analysis.")
        return

    st.caption(
        "Analysis is based on your current dataset."
    )

    numerical = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = [
        c for c in df.columns
        if c not in numerical
    ]

    columns = df.columns.tolist()

    tabs = st.tabs([
        "Overview",
        "Smart Insights",
        "Group Analysis",
        "Trend Analysis",
        "Chart Builder"
    ])

    # Overview
    with tabs[0]:

        st.subheader("Dataset Overview")
        show_metrics(generate_kpis(df))

        if numerical:
            selected = st.selectbox(
                "Select numerical column",
                numerical,
                key="analytics_numeric"
            )

            show_metrics(
                numerical_kpis(df, selected)
            )

        st.subheader("Dataset Preview")
        st.dataframe(
            df.head(100), width="stretch"
        )

    # Smart Insights
    with tabs[1]:

        st.subheader("Automatic Data Insights")

        insights = generate_insights(df)

        st.dataframe(
            insights, width="stretch",
            hide_index=True
        )

        download_report(
            insights,
            "smart_insights.csv",
            "analytics_insights_download"
        )

        st.subheader("Correlation Insights")

        correlations = correlation_insights(df)

        if correlations.empty:
            st.info("No strong correlations found.")
        else:
            st.dataframe(
                correlations, width="stretch"
            )

    # Group Analysis
    with tabs[2]:

        st.subheader("Group-wise Analysis")

        if categorical and numerical:

            c1, c2, c3 = st.columns(3)

            category = c1.selectbox(
                "Category", categorical,
                key="analytics_category"
            )

            value = c2.selectbox(
                "Numerical column", numerical,
                key="analytics_group_value"
            )

            method = c3.selectbox(
                "Aggregation",
                ["sum", "mean", "count", "min", "max"],
                key="analytics_method"
            )

            try:
                result = group_analysis(
                    df, category, value, method
                )

                st.dataframe(
                    result, width="stretch"
                )

                if not result.empty:
                    fig = px.bar(
                        result,
                        x=result.columns[0],
                        y=result.columns[1],
                        title="Group-wise Analysis"
                    )

                    st.plotly_chart(
                        fig, width="stretch",
                        key="analytics_group_chart"
                    )

                download_report(
                    result,
                    "group_analysis.csv",
                    "analytics_group_download"
                )

                st.subheader("Category Contribution")

                contribution = category_contribution(
                    df, category, value
                )

                st.dataframe(
                    contribution, width="stretch"
                )

            except Exception as e:
                st.error(f"Group analysis failed: {e}")

        else:
            st.info(
                "Categorical and numerical columns "
                "are required."
            )

    # Trend Analysis
    with tabs[3]:

        st.subheader("Time-Series Analysis")

        if categorical and numerical:

            c1, c2 = st.columns(2)

            date_col = c1.selectbox(
                "Date column",
                categorical,
                key="analytics_date"
            )

            value_col = c2.selectbox(
                "Value column",
                numerical,
                key="analytics_trend_value"
            )

            if st.button(
                "Analyze Trend",
                key="analytics_trend_button"
            ):
                try:
                    trend = trend_analysis(
                        df, date_col, value_col
                    )

                    if trend.empty:
                        st.info("No valid trend data.")

                    else:
                        show_metrics(
                            trend_summary(trend)
                        )

                        fig = px.line(
                            trend,
                            x="Period",
                            y="Value",
                            markers=True,
                            title="Trend Over Time"
                        )

                        st.plotly_chart(
                            fig, width="stretch",
                            key="analytics_trend_chart"
                        )

                        st.dataframe(
                            trend, width="stretch"
                        )

                        download_report(
                            trend,
                            "trend_analysis.csv",
                            "analytics_trend_download"
                        )

                except Exception as e:
                    st.error(f"Trend analysis failed: {e}")

        else:
            st.info(
                "A date column and numerical column "
                "are required."
            )

    # Chart Builder
    with tabs[4]:

        st.subheader("Custom Visualization Builder")

        chart_type = st.selectbox(
            "Chart type",
            CHART_TYPES,
            key="analytics_chart_type"
        )

        x = st.selectbox(
            "X-axis / Category",
            columns,
            key="analytics_chart_x"
        )

        y = None

        if chart_type != "Histogram":

            if numerical:
                y = st.selectbox(
                    "Y-axis / Value",
                    numerical,
                    key="analytics_chart_y"
                )

            elif chart_type != "Box":
                st.info("A numerical column is required.")
                return

        color = st.selectbox(
            "Color grouping",
            [None] + categorical,
            key="analytics_chart_color"
        )

        title = st.text_input(
            "Chart title",
            value=f"{chart_type} Analysis",
            key="analytics_chart_title"
        )

        try:
            fig = create_chart(
                df, chart_type,
                x=x, y=y,
                color=color,
                title=title
            )

            st.plotly_chart(
                fig, width="stretch",
                key="analytics_custom_chart"
            )

            st.download_button(
                "Download Interactive Chart",
                data=export_chart_html(fig),
                file_name="insightiq_chart.html",
                mime="text/html",
                key="analytics_chart_download"
            )

        except Exception as e:
            st.error(f"Chart generation failed: {e}")
