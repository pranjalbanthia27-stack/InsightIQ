
import pandas as pd
import plotly.graph_objects as go


def quality_metrics(df):
    rows, columns = df.shape
    cells = rows * columns

    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())

    completeness = (
        100 * (1 - missing / cells)
        if cells else 0
    )

    uniqueness = (
        100 * (1 - duplicates / rows)
        if rows and columns else 0
    )

    score = (completeness + uniqueness) / 2

    return {
        "Rows": rows,
        "Columns": columns,
        "Missing Values": missing,
        "Duplicate Rows": duplicates,
        "Completeness (%)": round(completeness, 2),
        "Uniqueness (%)": round(uniqueness, 2),
        "Quality Score (%)": round(score, 2)
    }


def compare_datasets(original, cleaned):

    before = quality_metrics(original)
    after = quality_metrics(cleaned)

    comparison = pd.DataFrame({
        "Metric": list(before.keys()),
        "Before": list(before.values()),
        "After": list(after.values())
    })

    comparison["Change"] = (
        comparison["After"] -
        comparison["Before"]
    ).round(2)

    return comparison


def improvement_summary(original, cleaned):

    before = quality_metrics(original)
    after = quality_metrics(cleaned)

    return {
        "quality_before": before["Quality Score (%)"],
        "quality_after": after["Quality Score (%)"],

        "quality_improvement": round(
            after["Quality Score (%)"] -
            before["Quality Score (%)"], 2
        ),

        "missing_reduced":
            before["Missing Values"] -
            after["Missing Values"],

        "duplicates_reduced":
            before["Duplicate Rows"] -
            after["Duplicate Rows"],

        "rows_removed":
            before["Rows"] - after["Rows"],

        "columns_change":
            after["Columns"] - before["Columns"]
    }


def comparison_chart(original, cleaned):

    before = quality_metrics(original)
    after = quality_metrics(cleaned)

    metrics = [
        "Completeness (%)",
        "Uniqueness (%)",
        "Quality Score (%)"
    ]

    fig = go.Figure()

    fig.add_bar(
        name="Before Cleaning",
        x=metrics,
        y=[before[m] for m in metrics],
        marker_color="#E5A04B"
    )

    fig.add_bar(
        name="After Cleaning",
        x=metrics,
        y=[after[m] for m in metrics],
        marker_color="#26976A"
    )

    fig.update_layout(
        title="Before vs After Data Quality",
        barmode="group",
        yaxis_title="Percentage",
        yaxis_range=[0, 105],
        template="plotly_white"
    )

    return fig


def comparison_csv(original, cleaned):

    return compare_datasets(
        original, cleaned
    ).to_csv(index=False).encode("utf-8")
