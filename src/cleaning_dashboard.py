
import streamlit as st
import pandas as pd
import hashlib

from src.cleaning_history import CleaningHistory
from src.column_manager import (
    rename_column,
    drop_columns,
    reorder_columns,
    convert_data_type
)
from src.outlier_handler import (
    detect_outliers,
    treat_outliers
)
from src.data_transformer import (
    scale_column,
    log_transform,
    encode_column
)


def render_cleaning_dashboard(df, uploaded_file):

    file_id = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    if st.session_state.get("cleaning_file_id") != file_id:

        st.session_state.cleaning_file_id = file_id
        st.session_state.cleaning_history = CleaningHistory(
            df, max_steps=10
        )

    history = st.session_state.cleaning_history
    current = history.current()

    st.header("Advanced Cleaning Workspace")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", len(current))
    c2.metric("Columns", current.shape[1])
    c3.metric("Missing Values",
              int(current.isna().sum().sum()))
    c4.metric("Duplicates",
              int(current.duplicated().sum()))

    a, b, c = st.columns(3)

    if a.button("Undo", disabled=not history.can_undo()):
        history.undo()
        st.rerun()

    if b.button("Redo", disabled=not history.can_redo()):
        history.redo()
        st.rerun()

    confirm_reset = st.checkbox("Confirm dataset reset")

    if c.button("Reset", disabled=not confirm_reset):
        history.reset()
        st.rerun()

    def apply_change(result, operation):

        size = result.memory_usage(deep=True).sum()

        if size > 20 * 1024 * 1024:
            raise ValueError(
                "Processed dataset exceeds the 20 MB limit."
            )

        history.add_step(result, operation)
        st.session_state.cleaning_message = operation
        st.rerun()

    message = st.session_state.pop(
        "cleaning_message", None
    )

    if message:
        st.success(f"Completed: {message}")

    tabs = st.tabs([
        "Column Management",
        "Outlier Treatment",
        "Transformation",
        "History",
        "Export"
    ])

    columns = current.columns.tolist()

    numeric = current.select_dtypes(
        include="number"
    ).columns.tolist()

    # COLUMN MANAGEMENT

    with tabs[0]:

        action = st.selectbox(
            "Select operation",
            ["Rename", "Delete", "Reorder", "Convert Type"]
        )

        try:

            if action == "Rename":

                col = st.selectbox("Column", columns)
                name = st.text_input("New column name")

                if st.button("Rename Column"):
                    apply_change(
                        rename_column(current, col, name),
                        f"Rename {col} to {name}"
                    )

            elif action == "Delete":

                selected = st.multiselect(
                    "Columns to delete", columns
                )

                confirm = st.checkbox(
                    "Confirm column deletion"
                )

                if st.button(
                    "Delete Columns",
                    disabled=not selected or not confirm
                ):
                    apply_change(
                        drop_columns(current, selected),
                        f"Delete {selected}"
                    )

            elif action == "Reorder":

                order = st.multiselect(
                    "Select columns in desired order",
                    columns,
                    default=columns
                )

                if st.button("Apply Column Order"):
                    apply_change(
                        reorder_columns(current, order),
                        "Reorder columns"
                    )

            else:

                col = st.selectbox(
                    "Column to convert", columns
                )

                dtype = st.selectbox(
                    "Target type",
                    ["numeric", "text", "datetime", "boolean"]
                )

                dayfirst = st.checkbox(
                    "Day-first date format",
                    value=True
                )

                result, report = convert_data_type(
                    current, col, dtype, dayfirst
                )

                st.write(report)

                confirm = st.checkbox(
                    "Confirm data type conversion"
                )

                if st.button(
                    "Convert Column",
                    disabled=not confirm
                ):
                    apply_change(
                        result,
                        f"Convert {col} to {dtype}"
                    )

        except Exception as e:
            st.error(str(e))

    # OUTLIER TREATMENT

    with tabs[1]:

        if not numeric:
            st.info("No numerical columns available.")

        else:

            col = st.selectbox(
                "Numerical column",
                numeric,
                key="outlier_col"
            )

            method = st.radio(
                "Detection method",
                ["IQR", "Z-score"]
            )

            treatment = st.selectbox(
                "Treatment",
                ["Detect only", "Remove", "Cap", "Median"]
            )

            try:

                mask, report = detect_outliers(
                    current, col, method
                )

                st.metric(
                    "Detected Outliers",
                    report["outlier_count"]
                )

                st.write(report)

                st.dataframe(
                    current.loc[mask].head(100),
                    width="stretch"
                )

                confirm = st.checkbox(
                    "Confirm outlier treatment"
                )

                if st.button(
                    "Apply Treatment",
                    disabled=(
                        not confirm
                        or treatment == "Detect only"
                        or report["outlier_count"] == 0
                    )
                ):

                    result, _ = treat_outliers(
                        current, col, method, treatment
                    )

                    apply_change(
                        result,
                        f"{treatment} outliers in {col}"
                    )

            except Exception as e:
                st.error(str(e))

    # TRANSFORMATION AND ENCODING

    with tabs[2]:

        action = st.selectbox(
            "Transformation method",
            [
                "Min-Max",
                "Standard",
                "Robust",
                "Log",
                "One-Hot",
                "Label"
            ]
        )

        encoding = action in ["One-Hot", "Label"]

        available = columns if encoding else numeric

        if not available:
            st.info("No suitable columns available.")

        else:

            col = st.selectbox(
                "Select column",
                available,
                key="transform_col"
            )

            st.caption(
                "Transformations modify the working dataset."
            )

            confirm = st.checkbox(
                "Confirm transformation"
            )

            if st.button(
                "Apply Transformation",
                disabled=not confirm
            ):

                try:

                    if action == "Log":
                        result = log_transform(current, col)

                    elif encoding:

                        result, mapping = encode_column(
                            current, col, action
                        )

                    else:

                        result = scale_column(
                            current, col, action
                        )

                    apply_change(
                        result,
                        f"{action} transformation: {col}"
                    )

                except Exception as e:
                    st.error(str(e))

    # CLEANING HISTORY

    with tabs[3]:

        records = history.get_history()

        if records:

            st.dataframe(
                pd.DataFrame(records),
                width="stretch"
            )

        else:
            st.info("No recent cleaning operations.")

    # EXPORT

    with tabs[4]:

        st.download_button(
            "Download Cleaned CSV",
            data=current.to_csv(index=False).encode("utf-8"),
            file_name="insightiq_cleaned.csv",
            mime="text/csv"
        )

    st.subheader("Current Dataset Preview")

    st.dataframe(
        current.head(100),
        width="stretch"
    )
