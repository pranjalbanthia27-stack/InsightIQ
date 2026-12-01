
import io
import joblib
import pandas as pd

from src.ml_engine import predict_new_data


def prepare_prediction_data(data, features):
    if isinstance(data, dict):
        data = pd.DataFrame([data])

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Invalid prediction data.")

    if data.empty:
        raise ValueError("Prediction data is empty.")

    missing = [col for col in features if col not in data.columns]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    return data[features].copy()


def single_prediction(result, values):
    data = prepare_prediction_data(values, result["features"])

    if len(data) != 1:
        raise ValueError("Exactly one row is required.")

    model = result["best_model"]
    prediction = predict_new_data(model, data)

    output = {"Prediction": prediction[0]}

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(data)[0]

        output["Probabilities"] = {
            str(label): float(prob)
            for label, prob in zip(model.classes_, probabilities)
        }

    return output


def batch_prediction(result, data):
    features = prepare_prediction_data(data, result["features"])
    model = result["best_model"]

    output = data.copy()

    name = "Prediction"
    while name in output.columns:
        name = "_" + name

    output[name] = predict_new_data(model, features)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)

        for i, label in enumerate(model.classes_):
            name = f"Probability_{label}"

            while name in output.columns:
                name = "_" + name

            output[name] = probabilities[:, i]

    return output


def export_predictions(data):
    return data.to_csv(index=False).encode("utf-8")


def export_model(result):
    buffer = io.BytesIO()

    joblib.dump({
        "model": result["best_model"],
        "model_name": result["best_model_name"],
        "features": result["features"],
        "target": result["target"],
        "problem_type": result["problem_type"]
    }, buffer)

    return buffer.getvalue()
