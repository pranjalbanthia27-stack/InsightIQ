import numpy as np
import pytest

from src.ml_evaluator import (
    evaluate_regression,
    evaluate_classification,
    get_confusion_matrix,
    get_classification_report,
    evaluate_model
)


def test_regression():

    metrics = evaluate_regression(
        [10, 20, 30], [10, 20, 30]
    )

    assert metrics["MAE"] == 0
    assert metrics["RMSE"] == 0
    assert metrics["R2 Score"] == 1

    print(metrics)


def test_regression_error():

    metrics = evaluate_regression(
        [10, 20], [12, 18]
    )

    assert metrics["MAE"] == 2
    assert metrics["RMSE"] == 2


def test_classification():

    metrics = evaluate_classification(
        [0, 1, 0, 1], [0, 1, 0, 1]
    )

    assert metrics["Accuracy"] == 1
    assert metrics["F1 Score"] == 1

    print(metrics)


def test_confusion_matrix():

    matrix = get_confusion_matrix(
        [0, 1, 0, 1], [0, 1, 1, 1]
    )

    assert matrix.shape == (2, 2)
    assert matrix.to_numpy().sum() == 4

    print(matrix)


def test_classification_report():

    report = get_classification_report(
        [0, 1, 0, 1], [0, 1, 0, 1]
    )

    assert not report.empty


def test_regression_evaluation():

    result = evaluate_model({
        "problem_type": "Regression",
        "y_test": [10, 20, 30],
        "predictions": [11, 19, 30]
    })

    assert "metrics" in result
    assert "Residual" in result["predictions"]


def test_classification_evaluation():

    result = evaluate_model({
        "problem_type": "Classification",
        "y_test": [0, 1, 0, 1],
        "predictions": [0, 1, 1, 1]
    })

    assert "confusion_matrix" in result
    assert "classification_report" in result


def test_invalid_problem():

    with pytest.raises(ValueError):
        evaluate_model({
            "problem_type": "Invalid",
            "y_test": [1, 2],
            "predictions": [1, 2]
        })