from fastapi import FastAPI, HTTPException
from pathlib import Path
import sys

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.regime_predictor import predict_latest


app = FastAPI(
    title="Financial Market Intelligence API",
    description="ML-based market regime prediction and risk analytics",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "project": "Financial Market Intelligence",
        "status": "online",
        "model": "Random Forest Market Regime Classifier"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.get("/predict/latest")
def predict_latest_regime():
    try:
        result = predict_latest()

        return {
            "status": "success",
            "prediction": result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
