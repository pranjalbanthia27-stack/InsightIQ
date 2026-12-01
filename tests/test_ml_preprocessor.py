import pandas as pd
import numpy as np
import pytest

from src.ml_preprocessor import (
    detect_problem_type,
    prepare_dataset,
    build_preprocessor,
    split_dataset
)


def sample_data():
    return pd.DataFrame({
        "Age": [20, 25, np.nan, 30, 35] * 4,
        "City": ["Jaipur", "Delhi", "Mumbai",
                 "Delhi", "Jaipur"] * 4,
        "Salary": [20000, 25000, 30000,
                   35000, 40000] * 4,
        "Purchased": [0, 1, 0, 1, 1] * 4
    })


def test_classification():
    df = sample_data()
    assert detect_problem_type(
        df["Purchased"]
    ) == "Classification"

    print("Classification detection passed!")


def test_regression():
    target = pd.Series(range(100, 150))

    assert detect_problem_type(
        target
    ) == "Regression"

    print("Regression detection passed!")


def test_prepare_dataset():
    df = sample_data()

    X, y = prepare_dataset(df, "Purchased")

    assert "Purchased" not in X.columns
    assert len(X) == len(y)

    print("Dataset preparation passed!")


def test_preprocessing():
    df = sample_data()

    X, y = prepare_dataset(df, "Purchased")

    processor = build_preprocessor(X)
    result = processor.fit_transform(X)

    assert not np.isnan(result).any()

    print("Preprocessing passed!")


def test_split():
    X, y = prepare_dataset(
        sample_data(), "Purchased"
    )

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, "Classification"
    )

    assert len(X_train) == 16
    assert len(X_test) == 4

    print("Train-test split passed!")


def test_invalid_target():
    with pytest.raises(ValueError):
        prepare_dataset(sample_data(), "Invalid")


def test_original_preserved():
    df = sample_data()
    original = df.copy(deep=True)

    prepare_dataset(df, "Purchased")

    pd.testing.assert_frame_equal(df, original)

    print("Original dataset preserved!")


def test_unknown_category():
    X, y = prepare_dataset(
        sample_data(), "Purchased"
    )

    processor = build_preprocessor(X)
    processor.fit(X)

    new_data = X.iloc[[0]].copy()
    new_data["City"] = "Chennai"

    result = processor.transform(new_data)

    assert result.shape[0] == 1

    print("Unknown category handling passed!")