
import pandas as pd

from src.outlier_handler import (
    detect_outliers,
    treat_outliers
)


def test_outlier_handling():

    df = pd.DataFrame({
        "Salary": [
            25000, 30000, 31000,
            35000, 28000, 500000, 32000
        ]
    })

    mask, report = detect_outliers(df, "Salary")

    assert report["outlier_count"] == 1

    print("\nDetected Outliers:")
    print(df[mask])

    for treatment in ["Remove", "Cap", "Median"]:
        cleaned, report = treat_outliers(
            df, "Salary", "IQR", treatment
        )

        assert cleaned["Salary"].max() < 500000

        if treatment == "Remove":
            assert len(cleaned) == 6
        else:
            assert len(cleaned) == 7

        print(f"\n{treatment} Treatment:")
        print(cleaned)

    assert df["Salary"].max() == 500000

    print("\nAll outlier treatment tests passed!")


def test_zscore():

    df = pd.DataFrame({
        "Value": [10] * 20 + [1000]
    })

    mask, report = detect_outliers(
        df, "Value", "Z-score"
    )

    assert report["outlier_count"] == 1

    print("\nZ-score detection test passed!")
