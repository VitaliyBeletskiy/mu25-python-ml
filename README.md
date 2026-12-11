# Predictive Maintenance

**Individual Project**

- **Course:** Python och maskininlärning
- **Programme:** MU25 — Mjukvaruutvecklare inom mobilitetstjänster 2025
- **Author:** Vitaliy Beletskiy

## Project Overview

This project uses machine learning to detect machine failures based on operating parameters and tool wear.

I use the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

Dataset: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Project Structure

```text
data/
    ai4i2020.csv
notebooks/
    01_dataset.ipynb
    02_eda.ipynb
    03_clustering.ipynb
    04_model_training.ipynb
models/
    predictive_maintenance.joblib
api/
    __init__.py
    app.py
feature_engineering.py
requirements.txt
pixi.toml
pixi.lock
README.md
```

## Machine Learning

I compared four classification models:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors

I selected Random Forest with three additional calculated features.

The final model achieved the following results on the test dataset:

| Metric | Baseline | Random Forest |
|---|---:|---:|
| Accuracy | 96.60% | 99.15% |
| Precision | 0.00% | 96.36% |
| Recall | 0.00% | 77.94% |
| F1 Score | 0.0000 | 0.8618 |

The model detected 53 out of 68 actual failures and produced 2 false alarms.

## Installation

The project uses Python 3.12.

### Using Pixi

```bash
pixi install
```

### Using pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Notebooks

```bash
pixi run jupyter lab
```

## Run API

Set the environment variables:

```bash
export JWT_SECRET_KEY=$(openssl rand -hex 32)
export API_USERNAME=admin
export API_PASSWORD=test123
```

Start the application from the project root:

```bash
pixi run python -m api.app
```

If using a Python virtual environment instead of Pixi:

```bash
python -m api.app
```

The API is available at:

http://127.0.0.1:5000

## API Endpoints

| Method | Endpoint | Authentication | Description |
|---|---|---|---|
| GET | /health | No | Check API status |
| GET | /model-info | No | Get model information |
| POST | /login | No | Get JWT access token |
| POST | /predict | JWT | Predict a single observation |
| POST | /predict-batch | JWT | Predict multiple observations |

## Authentication

Get an access token:

```bash
curl -X POST http://127.0.0.1:5000/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "test123"}'
```

Save the returned access token in a variable:

```bash
TOKEN="your_access_token"
```

## Prediction Example

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8,
    "Tool wear [min]": 0,
    "Type": "M"
  }'
```

Response:

```json
{
  "failure_probability": 0.0,
  "prediction": 0
}
```

Prediction classes:

- `0` — No Failure
- `1` — Failure

The saved pipeline calculates additional features and applies preprocessing automatically.

## Batch Prediction

The `/predict-batch` endpoint accepts a JSON array of observations and returns an array of predictions.

The input fields are the same as for `/predict`.

## Error Handling

The API returns the following HTTP status codes:

| Status | Description |
|---|---|
| 200 | Successful request |
| 400 | Invalid input data |
| 401 | Missing token or invalid login credentials |

## Limitations

- The dataset is synthetic.
- The number of failure cases is relatively small.
- The model misses about 22% of actual failures.
- The model detects failures but does not predict when a future failure will occur.
- Further testing with real industrial data is needed.
- The API uses a simple single-user authentication system for this educational project.
