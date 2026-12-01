import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.linear_model import (
    LinearRegression, Ridge, LogisticRegression
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier
)
from sklearn.model_selection import (
    cross_val_score, KFold, StratifiedKFold
)

from src.ml_preprocessor import (
    build_preprocessor,
    prepare_dataset,
    detect_problem_type,
    split_dataset
)


def get_models(problem_type):

    if problem_type == "Regression":
        return {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(),
            "Random Forest": RandomForestRegressor(
                n_estimators=100, random_state=42
            ),
            "Gradient Boosting": GradientBoostingRegressor(
                random_state=42
            )
        }

    if problem_type == "Classification":
        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, random_state=42
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100, random_state=42
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=42
            )
        }

    raise ValueError("Invalid problem type.")


def train_models(df, target_column, features=None,
                 problem_type=None, test_size=0.2):

    X, y = prepare_dataset(
        df, target_column, features
    )

    if problem_type is None:
        problem_type = detect_problem_type(y)

    models = get_models(problem_type)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, problem_type, test_size
    )

    if problem_type == "Classification":
        folds = min(5, int(y_train.value_counts().min()))

        if folds < 2:
            raise ValueError(
                "Insufficient samples per class."
            )

        cv = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=42
        )
        scoring = "f1_weighted"

    else:
        cv = KFold(
            n_splits=min(5, len(X_train)),
            shuffle=True,
            random_state=42
        )
        scoring = "neg_mean_absolute_error"

    results = []
    trained_models = {}
    errors = {}

    for name, model in models.items():

        try:
            pipeline = Pipeline([
                ("preprocessor", build_preprocessor(X_train)),
                ("model", model)
            ])

            scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=cv, scoring=scoring,
                error_score="raise"
            )

            pipeline.fit(X_train, y_train)

            trained_models[name] = pipeline

            results.append({
                "Model": name,
                "CV Score": float(np.mean(scores)),
                "CV Std": float(np.std(scores))
            })

        except Exception as e:
            errors[name] = str(e)

    if not results:
        raise ValueError(f"All models failed: {errors}")

    comparison = pd.DataFrame(results).sort_values(
        "CV Score", ascending=False
    ).reset_index(drop=True)

    best_name = comparison.iloc[0]["Model"]
    best_model = trained_models[best_name]

    predictions = best_model.predict(X_test)

    return {
        "problem_type": problem_type,
        "comparison": comparison,
        "best_model_name": best_name,
        "best_model": best_model,
        "trained_models": trained_models,
        "features": X.columns.tolist(),
        "target": target_column,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "scoring": scoring,
        "errors": errors
    }


def predict_new_data(model, new_data):
    return model.predict(new_data)