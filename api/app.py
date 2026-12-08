import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

import os

from flask_jwt_extended import (
    JWTManager,
    create_access_token,
    jwt_required
)


MODEL_PATH = Path(__file__).resolve().parent.parent / "models/predictive_maintenance.joblib"
model = joblib.load(MODEL_PATH)

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type"
]


app = Flask(__name__)


app.config["JWT_SECRET_KEY"] = os.environ["JWT_SECRET_KEY"]

jwt = JWTManager(app)


@app.post("/login")
def login():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON"}), 400

    username = data.get("username")
    password = data.get("password")

    if (
        username != os.environ["API_USERNAME"] or
        password != os.environ["API_PASSWORD"]
    ):
        return jsonify({"error": "Invalid credentials"}), 401

    token = create_access_token(identity=username)

    return jsonify({"access_token": token})

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.post("/predict")
@jwt_required()
def predict():
    data = request.get_json(silent=True)

    error = validate_input(data)

    if error:
        return jsonify(error), 400

    return jsonify(predict_rows([data])[0])

@app.get("/model-info")
def model_info():
    return jsonify({
        "model": "Random Forest",
        "task": "Binary classification",
        "features": FEATURES,
        "classes": {
            "0": "No Failure",
            "1": "Failure"
        }
    })

def validate_input(data):
    if not isinstance(data, dict):
        return {"error": "Invalid JSON"}

    missing = [feature for feature in FEATURES if feature not in data]

    if missing:
        return {"error": "Missing fields", "fields": missing}

    if data["Type"] not in ["L", "M", "H"]:
        return {"error": "Type must be L, M or H"}

    for feature in FEATURES:
        if feature != "Type":
            if type(data[feature]) not in (int, float):
                return {"error": f"{feature} must be a number"}

            if not math.isfinite(data[feature]):
                return {"error": f"{feature} must be finite"}

    return None

def predict_rows(rows):
    X = pd.DataFrame(rows, columns=FEATURES)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return [
        {
            "prediction": int(prediction),
            "failure_probability": float(probability)
        }
        for prediction, probability in zip(predictions, probabilities)
    ]

@app.post("/predict-batch")
@jwt_required()
def predict_batch():
    data = request.get_json(silent=True)

    if not isinstance(data, list) or not data:
        return jsonify({"error": "Expected a non-empty array"}), 400

    for index, row in enumerate(data):
        error = validate_input(row)

        if error:
            error["row_index"] = index
            return jsonify(error), 400

    return jsonify(predict_rows(data))

if __name__ == "__main__":
    app.run(debug=True)
