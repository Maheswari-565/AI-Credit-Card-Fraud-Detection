"""Configuration module for AI Credit Card Fraud Detection & Financial Risk Analysis.

Loads settings directly from models/config.json to maintain consistency
with trained model artifacts.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

CONFIG_FILE_PATH = MODELS_DIR / "config.json"
DNN_MODEL_PATH = MODELS_DIR / "dnn_model.keras"
AUTOENCODER_PATH = MODELS_DIR / "autoencoder.keras"
SCALER_PATH = MODELS_DIR / "scaler.pkl"


def load_model_config() -> Dict[str, Any]:
    """Load configuration from models/config.json."""
    if not CONFIG_FILE_PATH.exists():
        raise FileNotFoundError(f"Configuration file not found at: {CONFIG_FILE_PATH}")

    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# Load config parameters
_config = load_model_config()

FEATURE_NAMES: List[str] = _config.get(
    "features",
    [
        "Time",
        "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
        "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
        "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
        "Amount"
    ]
)

DNN_THRESHOLD: float = float(_config.get("dnn_threshold", 0.5))
DNN_WEIGHT: float = float(_config.get("dnn_weight", 0.70))
AUTOENCODER_WEIGHT: float = float(_config.get("autoencoder_weight", 0.30))
ANOMALY_REFERENCE: float = float(_config.get("anomaly_reference", 0.5082495139709728))

RISK_THRESHOLDS: Dict[str, float] = _config.get(
    "risk_thresholds",
    {"low": 25.0, "medium": 50.0, "high": 75.0}
)


def get_risk_level(hybrid_score: float) -> str:
    """Classify hybrid risk score into risk levels according to trained config."""
    low_th = RISK_THRESHOLDS.get("low", 25.0)
    med_th = RISK_THRESHOLDS.get("medium", 50.0)
    high_th = RISK_THRESHOLDS.get("high", 75.0)

    if hybrid_score < low_th:
        return "LOW"
    elif hybrid_score < med_th:
        return "MEDIUM"
    elif hybrid_score < high_th:
        return "HIGH"
    else:
        return "CRITICAL"
