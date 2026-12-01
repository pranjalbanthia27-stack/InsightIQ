
import hashlib
import pandas as pd
import streamlit as st
import plotly.express as px

from src.ml_preprocessor import detect_problem_type
from src.ml_engine import train_models
from src.ml_evaluator import (
    evaluate_regression,
    evaluate_classification,
    get_confusion_matrix,
    get_classification_report
)
from src.prediction_engine import (
    single_prediction,
    batch_prediction,
    export_predictions,
    export_model
)


def render_ml_dashboard(df):

    st.header("Machine Learning Studio")
    st.caption(
        "Train, compare and evaluate machine learning models."
    )

    if df.empty or len(df.columns) < 2:
        st.warning("Insufficient data for machine learning.")
        return

    if len(df) < 20:
        st.warning(
            "Upload a dataset with at least 20 rows "
            "to use Machine Learning Studio."
        )
        return

    signature = hashlib.sha256(
        df.to_json(date_format="iso").encode()
    ).hexdigest()

    if st.session_state.get("ml_dataset_signature") != signature:
        st.session_state["ml_result"] = None
        st.session_state["ml_dataset_signature"] = signature

    target = st.selectbox(
        "Select target column",
        df.columns,
        key="ml_target"
    )

    available = [c for c in df.columns if c != target]

    features = st.multiselect(
        "Select feature columns",
        available,
        default=available,
        key=f"ml_features_{signature}_{target}"
    )

    detected = detect_problem_type(df[target].dropna())

    problem = st.selectbox(
        "Problem type",
        ["Regression", "Classification"],
        index=0 if detected == "Regression" else 1,
        key=f"ml_problem_{signature}_{target}"
    )

    st.info(f"Automatically detected problem: {detected}")

    test_size = st.slider(
        "Test dataset percentage",
        10, 40, 20, 5,
        key="ml_test_size"
    )

    configuration = (
        target, tuple(features), problem, test_size
    )

    if st.session_state.get("ml_configuration") != configuration:
        st.session_state["ml_result"] = None
        st.session_state["ml_configuration"] = configuration

    if st.button("Train and Compare Models", key="ml_train"):

        if not features:
            st.warning("Select at least one feature.")
        else:
            st.session_state["ml_result"] = None

            try:
                with st.spinner("Training machine learning models..."):

                    result = train_models(
                        df,
                        target_column=target,
                        features=features,
                        problem_type=problem,
                        test_size=test_size / 100
                    )

                    st.session_state["ml_result"] = result

                st.success("Model training completed!")

            except Exception as e:
                st.error(f"Training failed: {e}")

    result = st.session_state.get("ml_result")

    if result is None:
        return

    model_tab, evaluation_tab, single_tab, batch_tab = st.tabs([
        "Model Comparison",
        "Model Evaluation",
        "Single Prediction",
        "Batch Prediction"
    ])

    with model_tab:

        st.subheader("Best Performing Model")
        st.success(result["best_model_name"])

        comparison = result["comparison"].copy()

        if result["problem_type"] == "Regression":
            comparison["CV Score"] = -comparison["CV Score"]
            comparison = comparison.rename(
                columns={"CV Score": "CV MAE"}
            )
            metric = "CV MAE"
            st.caption("Lower MAE indicates better performance.")
        else:
            comparison = comparison.rename(
                columns={"CV Score": "CV F1 Score"}
            )
            metric = "CV F1 Score"
            st.caption("Higher F1 score indicates better performance.")

        st.dataframe(comparison, width="stretch")

        fig = px.bar(
            comparison,
            x="Model",
            y=metric,
            color="Model",
            title="Cross-Validation Model Comparison"
        )

        st.plotly_chart(fig, width="stretch")

        if result.get("errors"):
            with st.expander("Model training warnings"):
                st.write(result["errors"])

        st.download_button(
            "Download Model Comparison",
            comparison.to_csv(index=False),
            "model_comparison.csv",
            "text/csv",
            key="ml_comparison_download"
        )

        st.download_button(
            "Download Trained Model",
            export_model(result),
            "insightiq_model.joblib",
            "application/octet-stream",
            key="ml_model_download"
        )

    with evaluation_tab:

        st.subheader("Test Dataset Performance")

        y_true = result["y_test"]
        y_pred = result["predictions"]

        if result["problem_type"] == "Regression":

            metrics = evaluate_regression(y_true, y_pred)

            cols = st.columns(len(metrics))

            for col, (name, value) in zip(cols, metrics.items()):
                col.metric(name, round(float(value), 4))

            actual = pd.DataFrame({
                "Actual": list(y_true),
                "Predicted": list(y_pred)
            })

            fig = px.scatter(
                actual,
                x="Actual",
                y="Predicted",
                title="Actual vs Predicted Values"
            )

            st.plotly_chart(fig, width="stretch")
            st.dataframe(actual, width="stretch")

        else:

            metrics = evaluate_classification(y_true, y_pred)

            cols = st.columns(len(metrics))

            for col, (name, value) in zip(cols, metrics.items()):
                col.metric(name, round(float(value), 4))

            matrix = get_confusion_matrix(y_true, y_pred)

            fig = px.imshow(
                matrix,
                text_auto=True,
                color_continuous_scale="Blues",
                title="Confusion Matrix"
            )

            st.plotly_chart(fig, width="stretch")

            st.subheader("Classification Report")
            report = get_classification_report(y_true, y_pred)

            if isinstance(report, pd.DataFrame):
                st.dataframe(report, width="stretch")
            else:
                st.write(report)

    with single_tab:

        st.subheader("Predict a New Record")

        values = {}
        training_data = result["X_train"]

        with st.form("ml_single_prediction_form"):

            for feature in result["features"]:

                column = training_data[feature].dropna()

                if (
                    pd.api.types.is_numeric_dtype(column)
                    and not pd.api.types.is_bool_dtype(column)
                ):
                    default = float(column.median()) if len(column) else 0.0

                    values[feature] = st.number_input(
                        str(feature),
                        value=default,
                        key=f"ml_input_{feature}"
                    )

                else:
                    options = column.unique().tolist()

                    if options:
                        values[feature] = st.selectbox(
                            str(feature),
                            options,
                            key=f"ml_input_{feature}"
                        )
                    else:
                        values[feature] = st.text_input(
                            str(feature),
                            key=f"ml_input_{feature}"
                        )

            submitted = st.form_submit_button("Generate Prediction")

        if submitted:
            try:
                prediction = single_prediction(result, values)

                st.success(
                    f"Predicted {result['target']}: "
                    f"{prediction['Prediction']}"
                )

                if "Probabilities" in prediction:

                    probabilities = pd.DataFrame({
                        "Class": list(prediction["Probabilities"]),
                        "Probability": list(
                            prediction["Probabilities"].values()
                        )
                    })

                    fig = px.bar(
                        probabilities,
                        x="Class",
                        y="Probability",
                        title="Classification Probabilities"
                    )

                    st.plotly_chart(fig, width="stretch")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    with batch_tab:

        st.subheader("Batch Predictions")

        template = result["X_train"][
            result["features"]
        ].head(5)

        st.download_button(
            "Download Sample Input Template",
            template.to_csv(index=False),
            "prediction_template.csv",
            "text/csv",
            key="ml_template_download"
        )

        uploaded = st.file_uploader(
            "Upload prediction dataset",
            type=["csv", "xlsx"],
            key="ml_batch_upload"
        )

        if uploaded is not None:

            try:
                uploaded.seek(0)

                if uploaded.name.lower().endswith(".csv"):
                    new_data = pd.read_csv(uploaded)
                else:
                    new_data = pd.read_excel(uploaded)

                st.dataframe(
                    new_data.head(),
                    width="stretch"
                )

                if st.button(
                    "Generate Batch Predictions",
                    key="ml_batch_predict"
                ):

                    predictions = batch_prediction(result, new_data)

                    st.success(
                        f"Generated {len(predictions)} predictions."
                    )

                    st.dataframe(
                        predictions,
                        width="stretch"
                    )

                    st.download_button(
                        "Download Predictions",
                        export_predictions(predictions),
                        "batch_predictions.csv",
                        "text/csv",
                        key="ml_batch_download"
                    )

            except Exception as e:
                st.error(f"Batch prediction failed: {e}")
