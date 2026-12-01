
import pandas as pd

from src.recommendation_engine import (
    generate_recommendations
)


def test_dirty_dataset():

    df = pd.read_csv("data/advanced_dirty.csv")
    report = generate_recommendations(df)

    print("\nSmart Recommendations:")
    print(report.to_string(index=False))

    issues = report["Issue"].tolist()

    assert any("duplicate" in x for x in issues)
    assert any("missing" in x for x in issues)
    assert any("outliers" in x for x in issues)
    assert any("text case" in x for x in issues)

    print("\nDirty dataset recommendations passed!")


def test_clean_dataset():

    df = pd.DataFrame({
        "Age": [21, 22, 23],
        "City": ["Jaipur", "Delhi", "Mumbai"]
    })

    report = generate_recommendations(df)

    assert report.iloc[0]["Priority"] == "Info"

    print("\nClean dataset test passed!")


def test_special_columns():

    df = pd.DataFrame({
        "Empty": [None, None, None],
        "Constant": [10, 10, 10],
        "City": [" Jaipur", "jaipur", "JAIPUR"]
    })

    report = generate_recommendations(df)
    issues = report["Issue"].tolist()

    assert "Completely empty column" in issues
    assert "Constant column" in issues
    assert "Extra whitespace" in issues
    assert "Inconsistent text case" in issues

    print("\nSpecial column tests passed!")


def test_empty_dataset():

    report = generate_recommendations(pd.DataFrame())

    assert report.iloc[0]["Issue"] == "Empty dataset"

    print("\nEmpty dataset test passed!")


def test_original_preserved():

    df = pd.read_csv("data/advanced_dirty.csv")
    original = df.copy(deep=True)

    generate_recommendations(df)

    pd.testing.assert_frame_equal(df, original)

    print("\nOriginal dataset preservation passed!")
