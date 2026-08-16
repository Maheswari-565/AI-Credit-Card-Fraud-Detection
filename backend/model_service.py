import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

# Suppress sklearn/unpickling & TF deprecation warnings
warnings.filterwarnings("ignore")

# Set TensorFlow environment variables before importing TF
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress info/warning messages
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU execution
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from backend.config import (
    ANOMALY_REFERENCE,
    AUTOENCODER_PATH,
    AUTOENCODER_WEIGHT,
    DNN_MODEL_PATH,
    DNN_THRESHOLD,
    DNN_WEIGHT,
    FEATURE_NAMES,
    SCALER_PATH,
    get_risk_level,
)
from backend.schemas import BatchAnalysisSummary, TransactionAnalysisResult

logger = logging.getLogger("fraud_detection_service")
logging.basicConfig(level=logging.INFO)


class ModelService:
    """Thread-safe singleton service for loading models and performing fraud predictions."""

    _instance: Optional["ModelService"] = None

    def __new__(cls) -> "ModelService":
        if cls._instance is None:
            cls._instance = super(ModelService, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.dnn_model: Optional[tf.keras.Model] = None
        self.autoencoder: Optional[tf.keras.Model] = None
        self.scaler: Optional[Any] = None
        self.load_models()
        self._initialized = True

    def load_models(self) -> None:
        """Load trained models and scaler from disk."""
        logger.info("Initializing ModelService: Loading artifacts...")

        # 1. Load StandardScaler
        if not SCALER_PATH.exists():
            raise FileNotFoundError(f"Scaler artifact not found at: {SCALER_PATH}")
        try:
            self.scaler = joblib.load(SCALER_PATH)
            logger.info("StandardScaler loaded successfully from %s", SCALER_PATH)
        except Exception as e:
            logger.error("Failed to load StandardScaler: %s", e)
            raise RuntimeError(f"Error loading StandardScaler: {e}") from e

        # 2. Load DNN Model
        if not DNN_MODEL_PATH.exists():
            raise FileNotFoundError(f"DNN Model artifact not found at: {DNN_MODEL_PATH}")
        try:
            # Custom objects or compile=False to avoid custom loss/metric issues during pure inference
            self.dnn_model = tf.keras.models.load_model(str(DNN_MODEL_PATH), compile=False)
            logger.info("DNN model loaded successfully from %s", DNN_MODEL_PATH)
        except Exception as e:
            logger.error("Failed to load DNN model: %s", e)
            raise RuntimeError(f"Error loading DNN model: {e}") from e

        # 3. Load Autoencoder Model
        if not AUTOENCODER_PATH.exists():
            raise FileNotFoundError(f"Autoencoder artifact not found at: {AUTOENCODER_PATH}")
        try:
            self.autoencoder = tf.keras.models.load_model(str(AUTOENCODER_PATH), compile=False)
            logger.info("Autoencoder model loaded successfully from %s", AUTOENCODER_PATH)
        except Exception as e:
            logger.error("Failed to load Autoencoder model: %s", e)
            raise RuntimeError(f"Error loading Autoencoder model: {e}") from e

        logger.info("All ML artifacts successfully initialized in ModelService.")

    @property
    def is_ready(self) -> bool:
        """Check if all required models and scalers are loaded."""
        return (
            self.dnn_model is not None
            and self.autoencoder is not None
            and self.scaler is not None
        )

    def validate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate presence of all 30 features and enforce exact training column ordering."""
        missing = [f for f in FEATURE_NAMES if f not in df.columns]
        if missing:
            raise ValueError(f"Missing required transaction features: {missing}")

        # Reorder to match exact training sequence
        df_ordered = df[FEATURE_NAMES].copy()

        # Coerce to numeric
        try:
            df_numeric = df_ordered.apply(pd.to_numeric, errors="coerce")
        except Exception as e:
            raise ValueError(f"Feature conversion to numeric failed: {e}") from e

        # Check for NaN / null values after coercion
        if df_numeric.isnull().values.any():
            nan_cols = df_numeric.columns[df_numeric.isnull().any()].tolist()
            raise ValueError(f"Non-numeric or null values found in columns: {nan_cols}")

        return df_numeric

    def analyze_single(self, transaction_data: Union[Dict[str, Any], pd.Series]) -> TransactionAnalysisResult:
        """Analyze a single transaction and return the risk analysis result."""
        if not self.is_ready:
            raise RuntimeError("ModelService is not ready. Models are not loaded.")

        if isinstance(transaction_data, pd.Series):
            df = transaction_data.to_frame().T
        elif isinstance(transaction_data, dict):
            df = pd.DataFrame([transaction_data])
        else:
            raise TypeError("transaction_data must be a dict or pandas Series.")

        df_validated = self.validate_features(df)
        results, _ = self._predict_dataframe(df_validated)
        return results[0]

    def analyze_batch(self, df: pd.DataFrame) -> Tuple[List[TransactionAnalysisResult], BatchAnalysisSummary]:
        """Analyze a batch DataFrame of transactions and return list of results + summary."""
        if not self.is_ready:
            raise RuntimeError("ModelService is not ready. Models are not loaded.")

        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        df_validated = self.validate_features(df)
        return self._predict_dataframe(df_validated)

    def _predict_dataframe(
        self, df_validated: pd.DataFrame
    ) -> Tuple[List[TransactionAnalysisResult], BatchAnalysisSummary]:
        """Core vectorized inference and calculation engine."""
        n_samples = len(df_validated)

        # 1. Scale features with saved StandardScaler
        scaled_features = self.scaler.transform(df_validated)

        # 2. Run DNN inference
        dnn_preds = self.dnn_model.predict(scaled_features, verbose=0, batch_size=256)
        fraud_probabilities = np.clip(dnn_preds.reshape(-1), 0.0, 1.0)
        fraud_percentages = fraud_probabilities * 100.0

        # 3. Run Autoencoder inference
        reconstructed = self.autoencoder.predict(scaled_features, verbose=0, batch_size=256)
        reconstruction_errors = np.mean(np.square(scaled_features - reconstructed), axis=1)

        # 4. Anomaly score (normalized to 0-100 against reference MSE)
        anomaly_scores = np.clip((reconstruction_errors / ANOMALY_REFERENCE) * 100.0, 0.0, 100.0)

        # 5. Hybrid financial risk score (weighted combination)
        dnn_contributions = DNN_WEIGHT * fraud_percentages
        ae_contributions = AUTOENCODER_WEIGHT * anomaly_scores
        hybrid_risk_scores = np.clip(dnn_contributions + ae_contributions, 0.0, 100.0)

        # 6. Categorize predictions and risk levels
        results: List[TransactionAnalysisResult] = []
        risk_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        fraud_count = 0

        for i in range(n_samples):
            f_prob = float(fraud_probabilities[i])
            f_pct = float(fraud_percentages[i])
            rec_err = float(reconstruction_errors[i])
            anom_score = float(anomaly_scores[i])
            hyb_score = float(hybrid_risk_scores[i])
            dnn_cont = float(dnn_contributions[i])
            ae_cont = float(ae_contributions[i])

            is_fraud = bool(f_prob >= DNN_THRESHOLD)
            prediction = "FRAUDULENT" if is_fraud else "NORMAL"
            if is_fraud:
                fraud_count += 1

            risk_level = get_risk_level(hyb_score)
            risk_counts[risk_level] = risk_counts.get(risk_level, 0) + 1

            # Include feature summary for single or small sets
            feat_summary = None
            if n_samples <= 100:
                feat_summary = {
                    "Time": float(df_validated.iloc[i]["Time"]),
                    "Amount": float(df_validated.iloc[i]["Amount"]),
                    "V1": float(df_validated.iloc[i]["V1"]),
                    "V2": float(df_validated.iloc[i]["V2"]),
                    "V3": float(df_validated.iloc[i]["V3"]),
                    "V4": float(df_validated.iloc[i]["V4"]),
                }

            result_item = TransactionAnalysisResult(
                transaction_index=i,
                fraud_probability=round(f_prob, 6),
                fraud_percentage=round(f_pct, 4),
                reconstruction_error=round(rec_err, 6),
                anomaly_score=round(anom_score, 4),
                hybrid_risk_score=round(hyb_score, 4),
                risk_level=risk_level,
                prediction=prediction,
                is_fraud=is_fraud,
                dnn_contribution=round(dnn_cont, 4),
                autoencoder_contribution=round(ae_cont, 4),
                features_summary=feat_summary,
            )
            results.append(result_item)

        normal_count = n_samples - fraud_count
        fraud_rate = round((fraud_count / n_samples) * 100.0, 4) if n_samples > 0 else 0.0
        avg_hybrid = round(float(np.mean(hybrid_risk_scores)), 4) if n_samples > 0 else 0.0
        avg_fraud_prob = round(float(np.mean(fraud_probabilities)), 6) if n_samples > 0 else 0.0
        avg_anomaly = round(float(np.mean(anomaly_scores)), 4) if n_samples > 0 else 0.0

        summary = BatchAnalysisSummary(
            total_transactions=n_samples,
            fraud_detected_count=fraud_count,
            normal_count=normal_count,
            fraud_rate_percentage=fraud_rate,
            average_hybrid_risk_score=avg_hybrid,
            average_fraud_probability=avg_fraud_prob,
            average_anomaly_score=avg_anomaly,
            risk_breakdown=risk_counts,
        )

        return results, summary


# Singleton instance accessor
_service_instance: Optional[ModelService] = None


def get_model_service() -> ModelService:
    """Return the singleton ModelService instance."""
    global _service_instance
    if _service_instance is None:
        _service_instance = ModelService()
    return _service_instance
