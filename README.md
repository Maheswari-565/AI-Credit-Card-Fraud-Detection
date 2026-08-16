## 🚀 Live Demo

You can try the deployed application here:

👉 [AI Credit Card Fraud Detection - Live Demo](https://ai-credit-card-fraud-detection-sob3.onrender.com)



# AI Credit Card Fraud Detection & Financial Risk Analysis

A production-grade, dual-engine AI financial security and fraud risk intelligence system powered by **FastAPI**, **TensorFlow/Keras**, and a **Cyber-FinTech Dashboard UI**.

The system integrates a **Supervised Deep Neural Network (DNN)** for direct fraud probability estimation and an **Unsupervised Autoencoder** for anomaly reconstruction, combining both into a single calibrated **Hybrid Financial Risk Score**.

---

## Architecture Overview

```
                          ┌──────────────────────────┐
                          │   Transaction Data       │
                          │   (30 Input Features)    │
                          └─────────────┬────────────┘
                                        │
                                        ▼
                          ┌──────────────────────────┐
                          │   StandardScaler (pkl)   │
                          └─────────────┬────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    │                                       │
                    ▼                                       ▼
     ┌─────────────────────────────┐         ┌─────────────────────────────┐
     │ Deep Neural Network (DNN)   │         │    Autoencoder (AE)         │
     │ Supervised Classification   │         │   Unsupervised Anomaly      │
     └──────────────┬──────────────┘         └──────────────┬──────────────┘
                    │                                       │
                    ▼                                       ▼
        Fraud Probability (0 - 1.0)              Reconstruction Error (MSE)
                    │                                       │
                    │                                       ▼
                    │                            Anomaly Score (0 - 100%)
                    │                                       │
                    └───────────────────┬───────────────────┘
                                        │
                                        ▼
     ┌─────────────────────────────────────────────────────────────────────┐
     │              Hybrid Risk Score Calculation                          │
     │   Risk = (0.70 × Fraud_Percentage) + (0.30 × Anomaly_Score)         │
     └──────────────────────────────────┬──────────────────────────────────┘
                                        │
                                        ▼
     ┌─────────────────────────────────────────────────────────────────────┐
     │                      Financial Risk Category                        │
     │    LOW (< 25) | MEDIUM (25-49) | HIGH (50-74) | CRITICAL (≥ 75)     │
     └─────────────────────────────────────────────────────────────────────┘
```

---

## Machine Learning Models & Calibration

All model artifacts are stored in `models/` and loaded at startup on CPU:

1. **Supervised Deep Neural Network (`models/dnn_model.keras`)**:
   - Calibrated output: `fraud_probability` $\in [0.0, 1.0]$
   - Classification Threshold: `0.50`
   - Fraud Percentage: `fraud_probability * 100`
   - Weight in Hybrid Engine: `70%` (`0.70`)

2. **Unsupervised Autoencoder (`models/autoencoder.keras`)**:
   - Reconstruction MSE: $\text{MSE} = \frac{1}{d} \sum_{j=1}^{d} (x_j - \hat{x}_j)^2$
   - Anomaly Reference Constant: `0.5082495139709728`
   - Normalized Anomaly Score: $\text{clip}\left(\frac{\text{MSE}}{0.5082495} \times 100, 0, 100\right)$
   - Weight in Hybrid Engine: `30%` (`0.30`)

3. **StandardScaler (`models/scaler.pkl`)**:
   - Preserves standard scaling fitted on credit card transaction distributions.

4. **Configuration (`models/config.json`)**:
   - Strictly defines the 30 continuous features:
     `Time`, `V1` through `V28`, and `Amount`.

---

## Risk Categorization Policy

| Risk Level | Score Range | Recommended Action | Description |
| :--- | :--- | :--- | :--- |
| **LOW** | `0.00 – 24.99%` | **ALLOW** | Transaction matches standard behavioral profile. |
| **MEDIUM** | `25.00 – 49.99%` | **STEP-UP AUTH (2FA)** | Moderate anomaly; trigger biometric / OTP challenge. |
| **HIGH** | `50.00 – 74.99%` | **HOLD / REVIEW** | Elevated fraud likelihood; flagged for manual review. |
| **CRITICAL** | `75.00 – 100.00%`| **BLOCK & FREEZE** | Immediate block; card freeze & security notification. |

---

## Project Structure

```
AI-Credit-Card-Fraud-Detection/
├── backend/
│   ├── __init__.py
│   ├── config.py              # Configuration & threshold constants
│   ├── schemas.py             # Pydantic validation schemas
│   ├── model_service.py       # Thread-safe ML inference service
│   └── main.py                # FastAPI REST API & static server
├── frontend/
│   ├── index.html             # Responsive cyber-fintech dashboard
│   ├── style.css              # Glassmorphic CSS styling & animations
│   └── script.js              # Client-side form & batch CSV processor
├── models/
│   ├── dnn_model.keras        # Trained DNN model
│   ├── autoencoder.keras      # Trained Autoencoder model
│   ├── scaler.pkl             # Trained StandardScaler
│   └── config.json            # Model parameters & feature order
├── data/
│   ├── sample_legitimate_transactions.csv
│   └── sample_fraudulent_transactions.csv
├── tests/
│   └── test_model.py          # Pytest integration & unit test suite
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation
└── .gitignore                 # Git ignore configuration
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.12)
- pip package manager

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Running the Application

### 1. Start the Backend API & Frontend Server
Run from the project root directory:
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Access the Application
- **Interactive Web Dashboard:** Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser.
- **Interactive Swagger API Docs:** Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
- **Redoc API Specification:** Open [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc).

---

## REST API Specification

### 1. Health Check
`GET /health`

**Response:**
```json
{
  "status": "healthy",
  "app_name": "AI Credit Card Fraud Detection System",
  "version": "1.0.0",
  "models_loaded": true,
  "dnn_model_loaded": true,
  "autoencoder_loaded": true,
  "scaler_loaded": true,
  "feature_count": 30,
  "dnn_threshold": 0.5,
  "dnn_weight": 0.7,
  "autoencoder_weight": 0.3,
  "anomaly_reference": 0.5082495139709728,
  "risk_thresholds": {
    "low": 25.0,
    "medium": 50.0,
    "high": 75.0
  }
}
```

### 2. Single Transaction Analysis
`POST /analyze`

**Request Body:**
```json
{
  "Time": 0.0,
  "Amount": 149.62,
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
  "V11": -0.5516,
  "V12": -0.617801,
  "V13": -0.99139,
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
  "V28": -0.021053
}
```

**Response:**
```json
{
  "transaction_index": null,
  "fraud_probability": 0.000845,
  "fraud_percentage": 0.0845,
  "reconstruction_error": 0.000712,
  "anomaly_score": 0.1401,
  "hybrid_risk_score": 0.1012,
  "risk_level": "LOW",
  "prediction": "NORMAL",
  "is_fraud": false,
  "dnn_contribution": 0.0592,
  "autoencoder_contribution": 0.042,
  "features_summary": { ... }
}
```

### 3. Bulk CSV Batch Inference
`POST /analyze-csv`

- **Content-Type:** `multipart/form-data`
- **Parameter:** `file` (UploadFile `.csv` with all 30 features)

**Response:**
```json
{
  "filename": "transactions.csv",
  "summary": {
    "total_transactions": 500,
    "fraud_detected_count": 12,
    "normal_count": 488,
    "fraud_rate_percentage": 2.4,
    "average_hybrid_risk_score": 3.82,
    "average_fraud_probability": 0.0241,
    "average_anomaly_score": 5.12,
    "risk_breakdown": {
      "LOW": 480,
      "MEDIUM": 8,
      "HIGH": 4,
      "CRITICAL": 8
    }
  },
  "results": [ ... ]
}
```

---

## Running Automated Tests

Run the complete pytest test suite:
```bash
python -m pytest tests/test_model.py -v
```

Tests verify:
- Accurate loading of models, scalers, and configuration parameters.
- Single transaction inference across legitimate and fraudulent inputs.
- Schema validation, missing column detection, and non-numeric value handling.
- Bulk CSV file parsing, batch prediction, and aggregation summary metrics.
- REST API endpoints (`/health`, `/analyze`, `/analyze-csv`).




