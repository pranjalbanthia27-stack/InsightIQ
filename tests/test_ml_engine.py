import pandas as pd
import numpy as np
import pytest

from src.ml_engine import (
    get_models,
    train_models,
    predict_new_data
)


def sample_data():
    return pd.DataFrame({
        "Experience": np.arange(1, 61),
        "City": ["Jaipur", "Delhi", "Mumbai"] * 20,
        "Salary": np.arange(1, 61) * 2000 + 15000,
        "Purchased": [0, 1] * 30
    })


def test_regression_models():
    assert len(get_models("Regression")) == 4


def test_classification_models():
    assert len(get_models("Classification")) == 4


def test_regression_training():
    result = train_models(
        sample_data(), "Salary",
        features=["Experience", "City"]
    )

    assert result["problem_type"] == "Regression"
    assert len(result["comparison"]) == 4

    print("\nRegression Model Comparison:")
    print(result["comparison"])
    print("Best Model:", result["best_model_name"])


def test_classification_training():
    result = train_models(
        sample_data(), "Purchased",
        features=["Experience", "City"]
    )

    assert result["problem_type"] == "Classification"
    assert len(result["comparison"]) == 4

    print("\nClassification Model Comparison:")
    print(result["comparison"])
    print("Best Model:", result["best_model_name"])


def test_prediction():
    result = train_models(
        sample_data(), "Salary",
        features=["Experience", "City"]
    )

    new_data = pd.DataFrame({
        "Experience": [10],
        "City": ["Jaipur"]
    })

    prediction = predict_new_data(
        result["best_model"], new_data
    )

    assert len(prediction) == 1
    print("Prediction:", prediction)


def test_invalid_problem():
    with pytest.raises(ValueError):
        get_models("Invalid")


def test_original_preserved():
    df = sample_data()
    original = df.copy(deep=True)

    train_models(
        df, "Salary",
        features=["Experience", "City"]
    )

    pd.testing.assert_frame_equal(df, original)