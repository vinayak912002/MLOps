from fastapi.testclient import TestClient
from services.api.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_ready_check():
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}

def test_predict_endpoint():
    payload = {
        "Time": 0.0,
        "V1": -1.359807,
        "V2": -0.072781,
        "Amount": 149.62
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "prediction" in response.json()
    assert "model_version" in response.json()
    assert "request_identifier" in response.json()
