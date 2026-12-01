
import streamlit as st
import pandas as pd

from src.data_quality import (
    assess_data_quality,
    column_quality_report
)

from src.statistical_profiler import (
    numerical_profile,
    categorical_profile,
    correlation_matrix,
    frequency_distribution,
    dataset_summary
)

from src.recommendation_engine import (
    generate_recommendations
)

from src.visual_profiler import (
    missing_values_chart,
    correlation_heatmap,
    histogram_chart,
    boxplot_chart,
    categorical_chart,
    scatter_chart
)


def render_profiling_dashboard(original_df, current_df):

    st.header("Advanced Data Profiling")

    source = st.radio(
        "Select dataset for profiling",
        ["Original Dataset", "Current Dataset"],
        index=1,
        horizontal=True,
        key="profiling_source"
    )

    df = (
        original_df.copy()
        if source == "Original Dataset"
        else current_df.copy()
    )

    if df.empty:
        st.warning("No data available for profiling.")
        return

    quality = assess_data_quality(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Quality Score",
              f"{quality['quality_score']:.2f}%")

    c2.metric("Completeness",
              f"{quality['completeness']:.2f}%")

    c3.metric("Uniqueness",
              f"{quality['uniqueness']:.2f}%")

    c4.metric("Quality Status",
              quality["quality_status"])

    st.progress(
        min(1.0, max(0.0, quality["quality_score"] / 100))
    )

    tabs = st.tabs([
        "Quality Overview",
        "Statistical Analysis",
        "Visual Analysis",
        "Smart Recommendations",
        "Quality Comparison"
    ])

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # Quality Overview

    with tabs[0]:

        st.subheader("Dataset Summary")

        summary = dataset_summary(df)

        st.dataframe(
            pd.DataFrame(
                list(summary.items()),
                columns=["Metric", "Value"]
            ),
            width="stretch",
            hide_index=True
        )

        st.subheader("Column Quality Report")

        st.dataframe(
            column_quality_report(df),
            width="stretch"
        )

        st.subheader("Missing Value Analysis")

        st.plotly_chart(
            missing_values_chart(df),
            width="stretch"
        )

    # Statistical Analysis

    with tabs[1]:

        st.subheader("Numerical Statistics")

        if numeric_cols:
            st.dataframe(
                numerical_profile(df),
                width="stretch"
            )
        else:
            st.info("No numerical columns available.")

        st.subheader("Categorical Statistics")

        if categorical_cols:

            st.dataframe(
                categorical_profile(df),
                width="stretch"
            )

            column = st.selectbox(
                "Select column for frequency analysis",
                categorical_cols,
                key="profile_frequency"
            )

            st.dataframe(
                frequency_distribution(df, column),
                width="stretch"
            )

        else:
            st.info("No categorical columns available.")

        st.subheader("Correlation Analysis")

        if len(numeric_cols) >= 2:

            method = st.selectbox(
                "Correlation method",
                ["pearson", "spearman", "kendall"],
                key="profile_correlation"
            )

            st.dataframe(
                correlation_matrix(df, method),
                width="stretch"
            )

            st.plotly_chart(
                correlation_heatmap(df, method),
                width="stretch"
            )

        else:
            st.info("At least two numerical columns required.")

    # Visual Analysis

    with tabs[2]:

        chart = st.selectbox(
            "Select visualization",
            [
                "Histogram",
                "Box Plot",
                "Categorical Chart",
                "Scatter Plot"
            ],
            key="profile_chart"
        )

        if chart in ["Histogram", "Box Plot"]:

            if numeric_cols:

                column = st.selectbox(
                    "Select numerical column",
                    numeric_cols,
                    key="profile_numeric"
                )

                if chart == "Histogram":

                    bins = st.slider(
                        "Number of bins",
                        5, 100, 20,
                        key="profile_bins"
                    )

                    fig = histogram_chart(df, column, bins)

                else:
                    fig = boxplot_chart(df, column)

                st.plotly_chart(fig, width="stretch")

            else:
                st.info("No numerical columns available.")

        elif chart == "Categorical Chart":

            if categorical_cols:

                column = st.selectbox(
                    "Select categorical column",
                    categorical_cols,
                    key="profile_category"
                )

                st.plotly_chart(
                    categorical_chart(df, column),
                    width="stretch"
                )

            else:
                st.info("No categorical columns available.")

        elif chart == "Scatter Plot":

            if len(numeric_cols) >= 2:

                x = st.selectbox(
                    "X-axis",
                    numeric_cols,
                    key="profile_x"
                )

                y = st.selectbox(
                    "Y-axis",
                    numeric_cols,
                    index=1,
                    key="profile_y"
                )

                st.plotly_chart(
                    scatter_chart(df, x, y),
                    width="stretch"
                )

            else:
                st.info("Two numerical columns required.")

    # Smart Recommendations

    with tabs[3]:

        st.subheader("Intelligent Cleaning Recommendations")

        recommendations = generate_recommendations(df)

        if recommendations.empty:
            st.success("No major data quality issues detected.")

        else:

            st.dataframe(
                recommendations,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "Download Recommendations",
                recommendations.to_csv(index=False),
                file_name="recommendations.csv",
                mime="text/csv",
                key="profile_recommendation_download"
            )

        st.caption(
            "Review recommendations before modifying your dataset."
        )

    # Before vs After Comparison

    with tabs[4]:

        st.subheader("Before vs After Cleaning")

        before = assess_data_quality(original_df)
        after = assess_data_quality(current_df)

        improvement = (
            after["quality_score"] -
            before["quality_score"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Original Quality",
            f"{before['quality_score']:.2f}%"
        )

        c2.metric(
            "Current Quality",
            f"{after['quality_score']:.2f}%"
        )

        c3.metric(
            "Quality Improvement",
            f"{improvement:+.2f} pp"
        )

        metrics = {
            "Rows": "rows",
            "Columns": "columns",
            "Missing Values": "missing_values",
            "Duplicate Rows": "duplicate_rows",
            "Completeness (%)": "completeness",
            "Uniqueness (%)": "uniqueness",
            "Quality Score (%)": "quality_score"
        }

        comparison = pd.DataFrame([
            {
                "Metric": label,
                "Before": before[key],
                "After": after[key],
                "Change": round(after[key] - before[key], 2)
            }
            for label, key in metrics.items()
        ])

        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True
        )

        chart_data = pd.DataFrame({
            "Before": [
                before["completeness"],
                before["uniqueness"],
                before["quality_score"]
            ],
            "After": [
                after["completeness"],
                after["uniqueness"],
                after["quality_score"]
            ]
        }, index=[
            "Completeness",
            "Uniqueness",
            "Quality Score"
        ])

        st.bar_chart(chart_data)

        st.download_button(
            "Download Quality Comparison",
            comparison.to_csv(index=False),
            file_name="quality_comparison.csv",
            mime="text/csv",
            key="profile_comparison_download"
        )

        st.caption(
            "Quality score measures completeness and uniqueness. "
            "It does not guarantee data accuracy."
        )
