from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_index_page():
    response = client.get("/")
    assert response.status_code == 200

def test_prediction_endpoint():
    payload = {
        "income": 50000,
        "age": 35,
        "children": 1,
        "marital_status": 1,
        "total_spent": 1000,
        "total_purchases": 10,
        "education": 2
    }
    # Test prediction endpoint
    response = client.post("/predict", data=payload)
    # Could be 200 (renders result.html) or json error
    assert response.status_code == 200


