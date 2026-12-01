
import pandas as pd
import numpy as np

from src.data_transformer import (
    scale_column,
    log_transform,
    encode_column
)


def test_scaling():

    df = pd.DataFrame({
        "Salary": [10000, 20000, 30000, 40000, 50000]
    })

    for method in ["Min-Max", "Standard", "Robust"]:

        result = scale_column(df, "Salary", method)

        print(f"\n{method} Scaling:")
        print(result)

        if method == "Min-Max":
            assert np.isclose(result["Salary"].min(), 0)
            assert np.isclose(result["Salary"].max(), 1)

        elif method == "Standard":
            assert np.isclose(result["Salary"].mean(), 0)
            assert np.isclose(
                result["Salary"].std(ddof=0), 1
            )

        else:
            assert np.isclose(result["Salary"].median(), 0)

    assert df["Salary"].max() == 50000

    print("\nAll scaling tests passed!")


def test_log_transformation():

    df = pd.DataFrame({
        "Sales": [0, 10, 100, 1000]
    })

    result = log_transform(df, "Sales")

    assert np.allclose(
        result["Sales"], np.log1p(df["Sales"])
    )

    print("\nLog Transformation:")
    print(result)


def test_encoding():

    df = pd.DataFrame({
        "City": ["Jaipur", "Delhi", "Mumbai", "Jaipur"]
    })

    result, _ = encode_column(df, "City", "One-Hot")

    assert len(result.columns) == 3
    assert "City_Jaipur" in result.columns

    print("\nOne-Hot Encoding:")
    print(result)

    result, mapping = encode_column(df, "City", "Label")

    assert result["City"].nunique() == 3
    assert mapping["Delhi"] == 0

    print("\nLabel Encoding:")
    print(result)
    print("Mapping:", mapping)

    print("\nAll encoding tests passed!")
