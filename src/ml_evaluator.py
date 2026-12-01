import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_regression(y_true, y_pred):

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(
            mean_squared_error(y_true, y_pred)
        )),
        "R2 Score": (
            float(r2_score(y_true, y_pred))
            if len(y_true) > 1 else None
        )
    }


def evaluate_classification(y_true, y_pred):

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(
            y_true, y_pred,
            average="weighted", zero_division=0
        )),
        "Recall": float(recall_score(
            y_true, y_pred,
            average="weighted", zero_division=0
        )),
        "F1 Score": float(f1_score(
            y_true, y_pred,
            average="weighted", zero_division=0
        ))
    }


def get_confusion_matrix(y_true, y_pred):

    labels = np.unique(
        np.concatenate([y_true, y_pred])
    )

    return pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=labels,
        columns=labels
    )


def get_classification_report(y_true, y_pred):

    report = classification_report(
        y_true, y_pred,
        output_dict=True,
        zero_division=0
    )

    return pd.DataFrame(report).T


def evaluate_model(result):

    y_true = result["y_test"]
    y_pred = result["predictions"]

    if result["problem_type"] == "Regression":

        return {
            "metrics": evaluate_regression(y_true, y_pred),
            "predictions": pd.DataFrame({
                "Actual": np.asarray(y_true),
                "Predicted": np.asarray(y_pred),
                "Residual": (
                    np.asarray(y_true) - np.asarray(y_pred)
                )
            })
        }

    if result["problem_type"] == "Classification":

        return {
            "metrics": evaluate_classification(y_true, y_pred),
            "confusion_matrix": get_confusion_matrix(
                y_true, y_pred
            ),
            "classification_report": get_classification_report(
                y_true, y_pred
            ),
            "predictions": pd.DataFrame({
                "Actual": np.asarray(y_true),
                "Predicted": np.asarray(y_pred)
            })
        }

    raise ValueError("Invalid problem type.")