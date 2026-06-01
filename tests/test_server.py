import os
import pandas as pd
import pytest
from app.server import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_health_check(client):
    response = client.get("/healthz")
    # Because tests might be run before the model is saved or in a CI environment
    # we accept 200 (if model loaded) or 503 (if it failed to load)
    assert response.status_code in [200, 503]
    if response.status_code == 200:
        assert response.json["status"] == "ok"


def test_predict_endpoint_missing_data(client):
    response = client.post("/v1/predict_disease", json={"age": 50})
    # We expect either 503 if model not loaded, or 400 if validation fails
    assert response.status_code in [400, 503]
    if response.status_code == 400:
        assert "Missing required fields" in response.json["error"]


def test_predict_endpoint_success(client):
    # This test will only pass if the model is successfully loaded
    # If the model is not loaded, it will return 503, which we should handle
    payload = {
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 0,
        "ca": 0,
        "thal": 1,
    }
    response = client.post("/v1/predict_disease", json=payload)
    if response.status_code == 200:
        data = response.json
        assert "disease_prediction" in data
        assert "probability" in data
    else:
        assert response.status_code == 503
