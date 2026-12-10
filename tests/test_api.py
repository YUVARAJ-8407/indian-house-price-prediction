"""Unit and integration tests for the FastAPI backend and prediction pipeline."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import api.main as api_main
from src.predict import format_inr

VALID_PAYLOAD = {
    "City": "Bengaluru",
    "Location": "Indiranagar",
    "Property_Area": 1450.0,
    "BHK": 3,
    "Bathrooms": 2,
    "Balcony": 2,
    "Property_Age": 4,
    "Floor": 5,
    "Furnishing_Status": "Semi-Furnished",
    "Parking": "Yes",
}


@pytest.fixture
def client() -> TestClient:
    """Create a FastAPI TestClient with lifespan management."""
    with TestClient(api_main.app) as test_client:
        yield test_client


def test_format_inr_indian_numbering() -> None:
    """Verify Indian numbering format (Lakhs and Crores)."""
    assert format_inr(8500000) == "\u20b985,00,000"
    assert format_inr(12500000) == "\u20b91,25,00,000"
    assert format_inr(95000) == "\u20b995,000"
    assert format_inr(750) == "\u20b9750"


def test_root_endpoint(client: TestClient) -> None:
    """Verify root endpoint returns API metadata."""
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "Indian House Price Prediction API"
    assert "endpoints" in body


def test_health_endpoint(client: TestClient) -> None:
    """Verify health endpoint confirms the model is loaded and ready."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_success(client: TestClient) -> None:
    """Verify successful prediction returns INR amount and formatted output."""
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["currency"] == "INR"
    assert isinstance(body["predicted_price_inr"], float)
    assert body["predicted_price_inr"] > 0
    assert body["formatted_price"].startswith("\u20b9")
    assert body["input_features"]["City"] == "Bengaluru"


def test_model_info_endpoint(client: TestClient) -> None:
    """Verify /model-info returns model algorithm, metrics, and dataset details."""
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["best_model_name"]
    assert "R2" in body["metrics"]
    assert "MAE" in body["metrics"]
    assert "RMSE" in body["metrics"]
    assert body["dataset_info"]["is_synthetic"] is True


def test_invalid_city_input(client: TestClient) -> None:
    """Verify unsupported city returns HTTP 422."""
    payload = {**VALID_PAYLOAD, "City": "Atlantis"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_location_for_city(client: TestClient) -> None:
    """Verify mismatched location for city returns HTTP 422."""
    payload = {**VALID_PAYLOAD, "City": "Mumbai", "Location": "Indiranagar"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_property_area(client: TestClient) -> None:
    """Verify non-positive property area returns HTTP 422."""
    payload = {**VALID_PAYLOAD, "Property_Area": 0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

    negative_payload = {**VALID_PAYLOAD, "Property_Area": -500}
    neg_response = client.post("/predict", json=negative_payload)
    assert neg_response.status_code == 422


def test_missing_and_invalid_fields(client: TestClient) -> None:
    """Verify missing required fields or out-of-range values return HTTP 422."""
    incomplete = dict(VALID_PAYLOAD)
    del incomplete["BHK"]
    missing_resp = client.post("/predict", json=incomplete)
    assert missing_resp.status_code == 422

    bad_bhk = {**VALID_PAYLOAD, "BHK": 12}
    bhk_resp = client.post("/predict", json=bad_bhk)
    assert bhk_resp.status_code == 422

    bad_furnishing = {**VALID_PAYLOAD, "Furnishing_Status": "Luxury"}
    furnish_resp = client.post("/predict", json=bad_furnishing)
    assert furnish_resp.status_code == 422


def test_model_loading_failure(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify API handles missing model file gracefully with HTTP 503."""
    missing_model_path = tmp_path / "nonexistent_model.pkl"
    monkeypatch.setattr(api_main, "MODEL_PATH", missing_model_path)
    api_main.app.state.model = None

    health_resp = client.get("/health")
    assert health_resp.status_code == 503
    assert health_resp.json()["model_loaded"] is False

    predict_resp = client.post("/predict", json=VALID_PAYLOAD)
    assert predict_resp.status_code == 503

    info_resp = client.get("/model-info")
    assert info_resp.status_code == 503
