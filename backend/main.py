"""FastAPI application entrypoint for AI Credit Card Fraud Detection & Financial Risk Analysis.
"""

import io
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    ANOMALY_REFERENCE,
    AUTOENCODER_WEIGHT,
    DNN_THRESHOLD,
    DNN_WEIGHT,
    FEATURE_NAMES,
    FRONTEND_DIR,
    RISK_THRESHOLDS,
)
from backend.model_service import ModelService, get_model_service
from backend.schemas import (
    BatchAnalysisResponse,
    BatchAnalysisSummary,
    HealthResponse,
    TransactionAnalysisResult,
    TransactionInput,
)

logger = logging.getLogger("fraud_api")
logging.basicConfig(level=logging.INFO)

# Maximum allowed CSV file size: 50MB
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager to initialize ML models once at server startup."""
    logger.info("Initializing models on FastAPI startup...")
    try:
        service = get_model_service()
        if not service.is_ready:
            raise RuntimeError("ModelService failed to load one or more ML artifacts.")
        logger.info("Application startup complete. Models are ready for inference.")
    except Exception as e:
        logger.error("Startup error loading models: %s", e)
        raise e
    yield
    logger.info("Application shutdown.")


app = FastAPI(
    title="AI Credit Card Fraud Detection & Financial Risk Analysis API",
    description="Dual-engine AI financial risk scoring combining Deep Neural Network and Autoencoder models.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local development and web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handler to return clean JSON without exposing Python stack traces
@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    logger.warning("Validation / Value error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": str(exc), "error_type": "ValidationError"},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Internal Server Error: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal error occurred during processing. Please verify input data format.", "error_type": "InternalServerError"},
    )


# --- REST API Endpoints ---

@app.get("/health", response_model=HealthResponse, tags=["Health & System"])
async def health_check() -> HealthResponse:
    """Check health and loaded status of the API and ML models."""
    service = get_model_service()
    dnn_loaded = service.dnn_model is not None
    ae_loaded = service.autoencoder is not None
    scaler_loaded = service.scaler is not None
    all_ready = dnn_loaded and ae_loaded and scaler_loaded

    return HealthResponse(
        status="healthy" if all_ready else "degraded",
        app_name="AI Credit Card Fraud Detection System",
        version="1.0.0",
        models_loaded=all_ready,
        dnn_model_loaded=dnn_loaded,
        autoencoder_loaded=ae_loaded,
        scaler_loaded=scaler_loaded,
        feature_count=len(FEATURE_NAMES),
        dnn_threshold=DNN_THRESHOLD,
        dnn_weight=DNN_WEIGHT,
        autoencoder_weight=AUTOENCODER_WEIGHT,
        anomaly_reference=ANOMALY_REFERENCE,
        risk_thresholds=RISK_THRESHOLDS,
    )


@app.post("/analyze", response_model=TransactionAnalysisResult, tags=["Inference"])
async def analyze_single_transaction(transaction: TransactionInput) -> TransactionAnalysisResult:
    """Analyze a single transaction with all 30 features and compute the hybrid financial risk score."""
    service = get_model_service()
    try:
        result = service.analyze_single(transaction.model_dump())
        return result
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ve))
    except Exception as e:
        logger.error("Failed to analyze transaction: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error evaluating model inference for transaction.",
        )


@app.post("/analyze-csv", response_model=BatchAnalysisResponse, tags=["Inference"])
async def analyze_csv(file: UploadFile = File(...)) -> BatchAnalysisResponse:
    """Upload and evaluate a CSV file containing transactions."""
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only CSV files (.csv) are accepted.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024*1024)} MB.",
        )

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse CSV file: {str(e)}",
        )

    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file contains no data rows.",
        )

    service = get_model_service()
    try:
        results, summary = service.analyze_batch(df)
        return BatchAnalysisResponse(
            filename=file.filename,
            summary=summary,
            results=results,
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ve))
    except Exception as e:
        logger.error("Error during batch CSV inference: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process batch CSV inference.",
        )


# Mount frontend static directory if exists
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="index.html not found.")
        return FileResponse(index_path)
