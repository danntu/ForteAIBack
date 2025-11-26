import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_endpoint():
    payload = {
        "cst_dim_id": 123456,
        "amount": 1000.0,
        "transdatetime": "2025-01-01 12:00:00",
        "direction": "test_direction",
        "last_phone_model_categorical": "iPhone",
        "last_os_categorical": "iOS"
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    assert "status" in response.json()
    assert "risk_score" in response.json()
    assert "message" in response.json()
