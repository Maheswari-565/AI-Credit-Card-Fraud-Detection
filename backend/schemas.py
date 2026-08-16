"""Pydantic schemas for data validation and API response formatting.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class TransactionInput(BaseModel):
    """Schema representing a single financial transaction with 30 features."""

    Time: float = Field(..., description="Seconds elapsed since the first transaction")
    V1: float = Field(..., description="PCA Feature V1")
    V2: float = Field(..., description="PCA Feature V2")
    V3: float = Field(..., description="PCA Feature V3")
    V4: float = Field(..., description="PCA Feature V4")
    V5: float = Field(..., description="PCA Feature V5")
    V6: float = Field(..., description="PCA Feature V6")
    V7: float = Field(..., description="PCA Feature V7")
    V8: float = Field(..., description="PCA Feature V8")
    V9: float = Field(..., description="PCA Feature V9")
    V10: float = Field(..., description="PCA Feature V10")
    V11: float = Field(..., description="PCA Feature V11")
    V12: float = Field(..., description="PCA Feature V12")
    V13: float = Field(..., description="PCA Feature V13")
    V14: float = Field(..., description="PCA Feature V14")
    V15: float = Field(..., description="PCA Feature V15")
    V16: float = Field(..., description="PCA Feature V16")
    V17: float = Field(..., description="PCA Feature V17")
    V18: float = Field(..., description="PCA Feature V18")
    V19: float = Field(..., description="PCA Feature V19")
    V20: float = Field(..., description="PCA Feature V20")
    V21: float = Field(..., description="PCA Feature V21")
    V22: float = Field(..., description="PCA Feature V22")
    V23: float = Field(..., description="PCA Feature V23")
    V24: float = Field(..., description="PCA Feature V24")
    V25: float = Field(..., description="PCA Feature V25")
    V26: float = Field(..., description="PCA Feature V26")
    V27: float = Field(..., description="PCA Feature V27")
    V28: float = Field(..., description="PCA Feature V28")
    Amount: float = Field(..., description="Transaction monetary amount")

    model_config = {
        "extra": "ignore",
        "json_schema_extra": {
            "example": {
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
                "Amount": 149.62
            }
        }
    }


class TransactionAnalysisResult(BaseModel):
    """Detailed analysis result for a transaction."""

    transaction_index: Optional[int] = Field(None, description="Index of the transaction if batch")
    fraud_probability: float = Field(..., description="DNN output probability between 0.0 and 1.0")
    fraud_percentage: float = Field(..., description="DNN probability scaled to 0-100%")
    reconstruction_error: float = Field(..., description="Autoencoder Mean Squared Error")
    anomaly_score: float = Field(..., description="Normalized anomaly score (0-100%)")
    hybrid_risk_score: float = Field(..., description="Combined weighted financial risk score (0-100%)")
    risk_level: str = Field(..., description="LOW, MEDIUM, HIGH, or CRITICAL")
    prediction: str = Field(..., description="NORMAL or FRAUDULENT")
    is_fraud: bool = Field(..., description="True if fraud_probability >= dnn_threshold")
    dnn_contribution: float = Field(..., description="Contribution of DNN to the hybrid score")
    autoencoder_contribution: float = Field(..., description="Contribution of Autoencoder to the hybrid score")
    features_summary: Optional[Dict[str, float]] = Field(None, description="Input features echo")


class BatchAnalysisSummary(BaseModel):
    """Aggregate statistics for a batch analysis run."""

    total_transactions: int
    fraud_detected_count: int
    normal_count: int
    fraud_rate_percentage: float
    average_hybrid_risk_score: float
    average_fraud_probability: float
    average_anomaly_score: float
    risk_breakdown: Dict[str, int]


class BatchAnalysisResponse(BaseModel):
    """Response payload for bulk CSV / batch analysis."""

    filename: str
    summary: BatchAnalysisSummary
    results: List[TransactionAnalysisResult]


class HealthResponse(BaseModel):
    """System health check response schema."""

    status: str
    app_name: str
    version: str
    models_loaded: bool
    dnn_model_loaded: bool
    autoencoder_loaded: bool
    scaler_loaded: bool
    feature_count: int
    dnn_threshold: float
    dnn_weight: float
    autoencoder_weight: float
    anomaly_reference: float
    risk_thresholds: Dict[str, float]
