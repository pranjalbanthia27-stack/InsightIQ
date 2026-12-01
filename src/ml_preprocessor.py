import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


def detect_problem_type(target):
    target = target.dropna()

    if target.empty:
        raise ValueError("Target column is empty.")

    if not pd.api.types.is_numeric_dtype(target):
        return "Classification"

    if target.nunique() <= 10 and (target % 1 == 0).all():
        return "Classification"

    return "Regression"


def prepare_dataset(df, target_column, features=None):

    if target_column not in df.columns:
        raise ValueError("Invalid target column.")

    data = df.copy()
    data = data.dropna(subset=[target_column])

    if features is None:
        features = [
            col for col in data.columns
            if col != target_column
        ]

    if not features:
        raise ValueError("Select at least one feature.")

    if target_column in features:
        raise ValueError("Target cannot be a feature.")

    X = data[features].copy()
    y = data[target_column].copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


def build_preprocessor(X):

    numerical = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = [
        col for col in X.columns
        if col not in numerical
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent",
            keep_empty_features=True
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    return ColumnTransformer([
        ("numerical", numeric_pipeline, numerical),
        ("categorical", categorical_pipeline, categorical)
    ])


def split_dataset(X, y, problem_type, test_size=0.2):

    if len(X) < 10:
        raise ValueError(
            "At least 10 valid rows are required."
        )

    stratify = (
        y if problem_type == "Classification"
        else None
    )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify
    )