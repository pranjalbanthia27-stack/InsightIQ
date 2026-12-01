from src.landing_page import render_landing_page
from src.ui_theme import apply_theme, render_header
from src.ai_assistant import render_ai_assistant
from src.sql_dashboard import render_sql_dashboard
from src.ml_dashboard import render_ml_dashboard
from src.analytics_dashboard import render_analytics_dashboard
from src.profiling_dashboard import render_profiling_dashboard
from src.cleaning_dashboard import render_cleaning_dashboard
import hashlib
import streamlit as st
import pandas as pd
from src.data_loader import load_dataset
from src.data_cleaner import clean_dataset

st.set_page_config(
    page_title="InsightIQ",
    page_icon="📊",
    layout="wide"
)

apply_theme()
render_header()
st.markdown("""
<style>

/* Sidebar background */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #172337, #1e293b
    );
}

/* Sidebar heading */
[data-testid="stSidebar"] h1 {
    font-size: 27px !important;
    font-weight: 750 !important;
}

/* Navigation heading */
[data-testid="stSidebar"]
[data-testid="stWidgetLabel"] p {
    font-size: 16px !important;
    font-weight: 600 !important;
}

/* Navigation spacing */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 10px !important;
}

/* Navigation cards */
[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(148, 163, 184, 0.08);
    padding: 13px 12px !important;
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 10px;
    width: 100%;
    cursor: pointer;
    transition: all 0.2s ease;
}

/* Navigation text */
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 16px !important;
    font-weight: 600 !important;
    color: #e2e8f0 !important;
}

/* Hover effect */
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #304766;
    border-color: #60a5fa;
}

/* Selected navigation card */
[data-testid="stSidebar"] div[role="radiogroup"]
label:has(input:checked) {
    background: linear-gradient(
        135deg, #2563eb, #1e40af
    );
    border-color: #60a5fa;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2);
}

/* Selected navigation text */
[data-testid="stSidebar"] div[role="radiogroup"]
label:has(input:checked) p {
    color: #ffffff !important;
}
/* Uniform navigation card width */
[data-testid="stSidebar"] div[role="radiogroup"] {
    width: 100% !important;
    align-items: stretch !important;
    gap: 10px !important;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    width: 100% !important;
    box-sizing: border-box !important;
    min-height: 48px !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("Data Workspace")
page = st.sidebar.radio(
    "Navigate Workspace",
    [
        "Dataset Overview",
        "Data Cleaning",
        "Data Profiling",
        "Data Analytics",
        "Machine Learning Studio",
        "SQL Workspace",
        "AI Assistant"
    ],
    key="workspace_navigation"
)

st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is None:
    for key in ["file_id", "original_df", "cleaned_df", "report"]:
        st.session_state.pop(key, None)

    render_landing_page()
    st.stop()

file_id = (
    uploaded_file.name,
    hashlib.sha256(uploaded_file.getvalue()).hexdigest()
)

if st.session_state.get("file_id") != file_id:
    try:
        df = load_dataset(uploaded_file)
        for key in [
            "cleaning_history",
            "cleaning_file_id",
            "cleaning_message",
            "ml_result",
            "ml_configuration",
            "ml_dataset_signature",
            "ai_dataset_id",
            "ai_messages",
            "ai_previous_question"
        ]:
            st.session_state.pop(key, None)

        st.session_state.original_df = df.copy()
        st.session_state.cleaned_df = None
        st.session_state.report = None
        st.session_state.file_id = file_id

    except Exception as e:
        st.error(f"Unable to load dataset: {e}")
        st.stop()

df = st.session_state.original_df

st.success("Dataset uploaded successfully!")
if page == "Dataset Overview":
    tab1, tab2, tab3 = st.tabs([
        "Dataset Overview",
        "Smart Data Cleaning",
        "Cleaning Report"
    ])

    with tab1:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Rows", len(df))
        c2.metric("Total Columns", len(df.columns))
        c3.metric("Missing Values", int(df.isna().sum().sum()))
        c4.metric("Duplicate Rows", int(df.duplicated().sum()))

        st.subheader("Original Dataset")
        st.dataframe(df.head(100), width="stretch")

        st.subheader("Column Information")

        info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values
        })

        st.dataframe(info, width="stretch")

    with tab2:

        st.subheader("Smart Data Cleaning")

        mode = st.radio(
            "Cleaning Mode",
            ["Automatic", "Custom"],
            horizontal=True
        )

        if mode == "Automatic":

            numeric = "median"
            categorical = "unknown"
            duplicates = True

            st.info(
                "Automatic mode uses median replacement, "
                "Unknown for missing categories and "
                "duplicate removal."
            )

        else:

            numeric = st.selectbox(
                "Numerical Missing Values",
                ["median", "mean", "zero", "skip"]
            )

            categorical = st.selectbox(
                "Categorical Missing Values",
                ["unknown", "mode", "skip"]
            )

            duplicates = st.checkbox(
                "Remove duplicate rows",
                value=True
            )

        st.caption(
            "Both modes remove completely empty rows and "
            "columns and trim text whitespace. "
            "Your original dataset remains unchanged."
        )

        confirm = st.checkbox(
            "I agree to apply the selected cleaning operations."
        )

        if st.button(
            "Clean Dataset",
            type="primary",
            disabled=not confirm
        ):
            try:
                with st.spinner("Cleaning your dataset..."):

                    cleaned, report = clean_dataset(
                        df,
                        numeric_method=numeric,
                        categorical_method=categorical,
                        remove_duplicates=duplicates
                    )

                    st.session_state.cleaned_df = cleaned
                    st.session_state.report = report
                    history = st.session_state.get("cleaning_history")
                    if history is not None:
                        history.add_step(
                            cleaned.copy(),
                            "Smart Data Cleaning"
                        )

                st.success("Dataset cleaning completed!")

            except Exception as e:
                st.error(f"Cleaning failed: {e}")

        if st.session_state.cleaned_df is not None:

            cleaned = st.session_state.cleaned_df

            st.subheader("Cleaned Dataset")
            st.dataframe(cleaned.head(100), width="stretch")

            st.download_button(
                "Download Cleaned CSV",
                data=cleaned.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

            if st.button("Restore Original Dataset"):
                st.session_state.cleaned_df = None
                st.session_state.report = None

                history = st.session_state.get("cleaning_history")
                if history is not None:
                    history.reset()

                st.rerun()

    with tab3:

        if st.session_state.report is None:

            st.info("Clean your dataset to generate a report.")

        else:

            report = st.session_state.report

            st.subheader("Before and After Cleaning")

            comparison = pd.DataFrame({
                "Metric": [
                    "Total Rows",
                    "Total Columns",
                    "Missing Values",
                    "Duplicate Rows"
                ],
                "Before": [
                    report["original_rows"],
                    report["original_columns"],
                    report["missing_before"],
                    int(df.duplicated().sum())
                ],
                "After": [
                    report["cleaned_rows"],
                    report["cleaned_columns"],
                    report["missing_after"],
                    int(
                        st.session_state.cleaned_df
                        .duplicated().sum()
                    )
                ]
            })

            st.dataframe(comparison, width="stretch")

            st.metric(
                "Duplicates Removed",
                report["duplicates_removed"]
            )

            st.download_button(
                "Download Cleaning Report",
                data=comparison.to_csv(index=False),
                file_name="cleaning_report.csv",
                mime="text/csv"
            )
    st.divider()
if page != "Dataset Overview":

    if df.memory_usage(deep=True).sum() > 20 * 1024 * 1024:
        st.warning(
            "Dataset is too large for advanced processing."
        )
        st.stop()

    history = st.session_state.get("cleaning_history")

    if history is not None:
        current_df = history.current()

    elif st.session_state.cleaned_df is not None:
        current_df = st.session_state.cleaned_df.copy()

    else:
        current_df = df.copy()

    if page == "Data Cleaning":

        render_cleaning_dashboard(df, uploaded_file)

    elif page == "Data Profiling":

        render_profiling_dashboard(df, current_df)

    elif page == "Data Analytics":

        render_analytics_dashboard(current_df)

    elif page == "Machine Learning Studio":

        render_ml_dashboard(current_df)

    elif page == "SQL Workspace":

        render_sql_dashboard(current_df)

    elif page == "AI Assistant":

        render_ai_assistant(current_df)
