
import pandas as pd
import numpy as np

from sklearn.preprocessing import (
    MinMaxScaler,
    StandardScaler,
    RobustScaler
)


def scale_column(df, column, method="Min-Max"):

    result = df.copy()

    if not pd.api.types.is_numeric_dtype(result[column]):
        raise ValueError("Select a numerical column.")

    values = result[[column]].astype(float)

    if values[column].isna().all():
        raise ValueError("Column contains no valid values.")

    if np.isinf(values.to_numpy()).any():
        raise ValueError("Remove infinite values first.")

    scalers = {
        "Min-Max": MinMaxScaler(),
        "Standard": StandardScaler(),
        "Robust": RobustScaler()
    }

    if method not in scalers:
        raise ValueError("Invalid scaling method.")

    result[column] = scalers[method].fit_transform(
        values
    ).ravel()

    return result


def log_transform(df, column):

    result = df.copy()

    if not pd.api.types.is_numeric_dtype(result[column]):
        raise ValueError("Select a numerical column.")

    values = result[column].dropna()

    if not np.isfinite(values).all():
        raise ValueError("Remove infinite values first.")

    if (values < 0).any():
        raise ValueError("Negative values are not supported.")

    result[column] = np.log1p(result[column])

    return result


def encode_column(df, column, method="One-Hot"):

    result = df.copy()

    if method == "One-Hot":

        if result[column].nunique() > 50:
            raise ValueError("Too many unique categories.")

        encoded = pd.get_dummies(
            result[[column]],
            columns=[column],
            dtype=int,
            dummy_na=result[column].isna().any()
        )

        remaining = result.drop(columns=[column])

        if (
            encoded.columns.duplicated().any()
            or encoded.columns.isin(remaining.columns).any()
        ):
            raise ValueError("Encoded column name conflict.")

        result = pd.concat(
            [remaining, encoded], axis=1
        )

        mapping = None

    elif method == "Label":

        codes, categories = pd.factorize(
            result[column], sort=True
        )

        mapping = {
            str(value): i
            for i, value in enumerate(categories)
        }

        result[column] = pd.array(
            codes, dtype="Int64"
        )

        result[column] = result[column].replace(
            -1, pd.NA
        )

    else:
        raise ValueError("Invalid encoding method.")

    return result, mapping
