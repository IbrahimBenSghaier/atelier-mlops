"""Tests de l'API FastAPI (atelier 4)."""

from pathlib import Path

import pytest

MODEL_FILE = Path(__file__).resolve().parent.parent / "model.joblib"

if not MODEL_FILE.exists():
    pytest.skip("model.joblib absent : lancer le flow train", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402

client = TestClient(app)

VALID = {
    "CreditScore": 619,
    "Gender": 0,
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_valid():
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)


def test_predict_missing_feature():
    data = {k: v for k, v in VALID.items() if k != "Age"}
    response = client.post("/predict", json=data)
    assert response.status_code == 422


def test_predict_wrong_type():
    response = client.post("/predict", json={**VALID, "Age": "abc"})
    assert response.status_code == 422
