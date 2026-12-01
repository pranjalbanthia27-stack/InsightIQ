
import io
import joblib
import pytest
import pandas as pd

from sklearn.linear_model import LinearRegression, LogisticRegression

from src.prediction_engine import (
    prepare_prediction_data,
    single_prediction,
    batch_prediction,
    export_predictions,
    export_model
)


@pytest.fixture
def regression():
    X = pd.DataFrame({"Experience": [1, 2, 3, 4, 5]})
    y = [10000, 20000, 30000, 40000, 50000]

    model = LinearRegression().fit(X, y)

    return {
        "best_model": model,
        "best_model_name": "Linear Regression",
        "features": ["Experience"],
        "target": "Salary",
        "problem_type": "Regression"
    }


def test_single_prediction(regression):
    result = single_prediction(regression, {"Experience": 6})

    assert result["Prediction"] == pytest.approx(60000)
    print("Single prediction:", result)


def test_batch_prediction(regression):
    data = pd.DataFrame({"Experience": [6, 7, 8]})
    result = batch_prediction(regression, data)

    assert len(result) == 3
    assert result["Prediction"].tolist() == pytest.approx(
        [60000, 70000, 80000]
    )
    print(result)


def test_classification():
    X = pd.DataFrame({"Score": [1, 2, 3, 8, 9, 10]})
    model = LogisticRegression().fit(X, [0, 0, 0, 1, 1, 1])

    result = {
        "best_model": model,
        "features": ["Score"]
    }

    output = single_prediction(result, {"Score": 9})

    assert output["Prediction"] == 1
    assert sum(output["Probabilities"].values()) == pytest.approx(1)
    print(output)


def test_missing_features():
    with pytest.raises(ValueError):
        prepare_prediction_data({"Age": 25}, ["Experience"])


def test_empty_dataset():
    with pytest.raises(ValueError):
        prepare_prediction_data(pd.DataFrame(), ["Experience"])


def test_csv_export():
    data = pd.DataFrame({"Prediction": [100, 200]})
    assert b"Prediction" in export_predictions(data)


def test_model_export(regression):
    exported = export_model(regression)
    loaded = joblib.load(io.BytesIO(exported))

    assert loaded["features"] == ["Experience"]

    prediction = loaded["model"].predict(
        pd.DataFrame({"Experience": [6]})
    )

    assert prediction[0] == pytest.approx(60000)


def test_original_preserved(regression):
    data = pd.DataFrame({"Experience": [6, 7]})
    original = data.copy()

    batch_prediction(regression, data)

    pd.testing.assert_frame_equal(data, original)


def test_batch_classification():
    X = pd.DataFrame({"Score": [1, 2, 3, 8, 9, 10]})
    model = LogisticRegression().fit(X, [0, 0, 0, 1, 1, 1])

    result = {
        "best_model": model,
        "features": ["Score"]
    }

    output = batch_prediction(result, X)

    assert "Probability_0" in output.columns
    assert "Probability_1" in output.columns
    assert len(output) == 6
