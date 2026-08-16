"""Unit and Integration Tests for AI Credit Card Fraud Detection.

Covers:
- Configuration validation
- ML Model loading & singleton service
- Feature order and missing feature handling
- Single transaction prediction & risk calculation
- Batch CSV inference and statistics
- FastAPI REST endpoints (/health, /analyze, /analyze-csv)
"""

import io
import pytest
from fastapi.testclient import TestClient

from backend.config import (
    ANOMALY_REFERENCE,
    AUTOENCODER_WEIGHT,
    DNN_THRESHOLD,
    DNN_WEIGHT,
    FEATURE_NAMES,
    RISK_THRESHOLDS,
    get_risk_level,
)
from backend.main import app
from backend.model_service import get_model_service


@pytest.fixture(scope="session")
def client():
    """Create a FastAPI test client session."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def model_service():
    """Retrieve initialized ModelService instance."""
    return get_model_service()


@pytest.fixture
def sample_normal_transaction():
    """Sample legitimate transaction data (30 features)."""
    return {
        "Time": 0.0,
        "V1": -1.359807,
        "V2": -0.072781,
        "V3": 2.536347,
        "V4": 1.378155,
        "V5": -0.338321,
        "V6": 0.462388,
        "V7": 0.239599,
        "V8": 0.098698,
        "V9": 0.363787,
        "V10": 0.090794,
        "V11": -0.551600,
        "V12": -0.617801,
        "V13": -0.991390,
        "V14": -0.311169,
        "V15": 1.468177,
        "V16": -0.470401,
        "V17": 0.207971,
        "V18": 0.025791,
        "V19": 0.403993,
        "V20": 0.251412,
        "V21": -0.018307,
        "V22": 0.277838,
        "V23": -0.110474,
        "V24": 0.066928,
        "V25": 0.128539,
        "V26": -0.189115,
        "V27": 0.133558,
        "V28": -0.021053,
        "Amount": 149.62,
    }


@pytest.fixture
def sample_fraud_transaction():
    """Sample known fraudulent transaction data."""
    return {
        "Time": 406.0,
        "V1": -2.312227,
        "V2": 1.951992,
        "V3": -1.609851,
        "V4": 3.997906,
        "V5": -0.522188,
        "V6": -1.426545,
        "V7": -2.537387,
        "V8": 1.391657,
        "V9": -2.770089,
        "V10": -2.772272,
        "V11": 3.202033,
        "V12": -2.899907,
        "V13": -0.595222,
        "V14": -4.289254,
        "V15": 0.389724,
        "V16": -1.140747,
        "V17": -2.830056,
        "V18": -0.016822,
        "V19": 0.416956,
        "V20": 0.126911,
        "V21": 0.517232,
        "V22": -0.035049,
        "V23": -0.465211,
        "V24": 0.320198,
        "V25": 0.044519,
        "V26": 0.177840,
        "V27": 0.261145,
        "V28": -0.143276,
        "Amount": 0.00,
    }


# ============================================================
# 1. Configuration Tests
# ============================================================

def test_config_properties():
    """Verify that configuration settings match expected values."""
    assert len(FEATURE_NAMES) == 30
    assert FEATURE_NAMES[0] == "Time"
    assert FEATURE_NAMES[-1] == "Amount"
    assert DNN_THRESHOLD == 0.5
    assert DNN_WEIGHT == 0.70
    assert AUTOENCODER_WEIGHT == 0.30
    assert pytest.approx(ANOMALY_REFERENCE, rel=1e-3) == 0.5082495
    assert RISK_THRESHOLDS["low"] == 25.0
    assert RISK_THRESHOLDS["medium"] == 50.0
    assert RISK_THRESHOLDS["high"] == 75.0


def test_risk_level_logic():
    """Test the risk categorization thresholds."""
    assert get_risk_level(10.0) == "LOW"
    assert get_risk_level(24.99) == "LOW"
    assert get_risk_level(25.0) == "MEDIUM"
    assert get_risk_level(49.99) == "MEDIUM"
    assert get_risk_level(50.0) == "HIGH"
    assert get_risk_level(74.99) == "HIGH"
    assert get_risk_level(75.0) == "CRITICAL"
    assert get_risk_level(99.9) == "CRITICAL"


# ============================================================
# 2. Model Service & Inference Tests
# ============================================================

def test_model_service_initialization(model_service):
    """Verify that models and scaler load properly."""
    assert model_service.is_ready is True
    assert model_service.dnn_model is not None
    assert model_service.autoencoder is not None
    assert model_service.scaler is not None


def test_single_normal_transaction(model_service, sample_normal_transaction):
    """Verify inference on a legitimate transaction."""
    result = model_service.analyze_single(sample_normal_transaction)
    assert result.fraud_probability >= 0.0
    assert result.fraud_probability <= 1.0
    assert result.fraud_percentage >= 0.0
    assert result.reconstruction_error >= 0.0
    assert result.anomaly_score >= 0.0
    assert result.hybrid_risk_score >= 0.0
    assert result.risk_level in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert result.prediction in ["NORMAL", "FRAUDULENT"]
    assert result.is_fraud == (result.fraud_probability >= DNN_THRESHOLD)


def test_single_fraud_transaction(model_service, sample_fraud_transaction):
    """Verify inference on a known fraudulent transaction."""
    result = model_service.analyze_single(sample_fraud_transaction)
    assert result.fraud_probability > 0.5
    assert result.prediction == "FRAUDULENT"
    assert result.is_fraud is True
    assert result.risk_level in ["HIGH", "CRITICAL"]


def test_missing_features_raises_error(model_service, sample_normal_transaction):
    """Ensure missing columns in input raise ValueError."""
    incomplete = sample_normal_transaction.copy()
    del incomplete["V10"]
    del incomplete["Amount"]

    with pytest.raises(ValueError) as excinfo:
        model_service.analyze_single(incomplete)
    assert "Missing required transaction features" in str(excinfo.value)
    assert "V10" in str(excinfo.value)
    assert "Amount" in str(excinfo.value)


def test_non_numeric_features_raises_error(model_service, sample_normal_transaction):
    """Ensure string / invalid numerical values raise ValueError."""
    corrupted = sample_normal_transaction.copy()
    corrupted["Amount"] = "INVALID_NUMBER"

    with pytest.raises(ValueError) as excinfo:
        model_service.analyze_single(corrupted)
    assert "Non-numeric or null values found" in str(excinfo.value)


# ============================================================
# 3. API Endpoint Tests
# ============================================================

def test_api_health(client):
    """Test GET /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] is True
    assert data["dnn_model_loaded"] is True
    assert data["autoencoder_loaded"] is True
    assert data["scaler_loaded"] is True
    assert data["feature_count"] == 30


def test_api_analyze_valid(client, sample_normal_transaction):
    """Test POST /analyze with valid transaction."""
    response = client.post("/analyze", json=sample_normal_transaction)
    assert response.status_code == 200
    data = response.json()
    assert "fraud_probability" in data
    assert "anomaly_score" in data
    assert "hybrid_risk_score" in data
    assert "risk_level" in data
    assert "prediction" in data


def test_api_analyze_missing_field(client, sample_normal_transaction):
    """Test POST /analyze with missing required fields returns 422."""
    bad_data = sample_normal_transaction.copy()
    del bad_data["Amount"]
    response = client.post("/analyze", json=bad_data)
    assert response.status_code == 422


def test_api_analyze_csv(client, sample_normal_transaction, sample_fraud_transaction):
    """Test POST /analyze-csv with a valid CSV file upload."""
    import pandas as pd

    df = pd.DataFrame([sample_normal_transaction, sample_fraud_transaction])
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    response = client.post(
        "/analyze-csv",
        files={"file": ("test_batch.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "test_batch.csv"
    assert data["summary"]["total_transactions"] == 2
    assert len(data["results"]) == 2
    assert "fraud_detected_count" in data["summary"]
    assert "risk_breakdown" in data["summary"]


def test_api_analyze_csv_invalid_extension(client):
    """Test POST /analyze-csv rejecting non-CSV uploads."""
    response = client.post(
        "/analyze-csv",
        files={"file": ("test.txt", io.BytesIO(b"hello world"), "text/plain")},
    )
    assert response.status_code == 400
    assert "Invalid file type" in response.json()["detail"]


def test_api_analyze_csv_empty(client):
    """Test POST /analyze-csv rejecting empty uploads."""
    response = client.post(
        "/analyze-csv",
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert response.status_code == 400
