"""
Phase 4: Production FastAPI Prediction Service.
- Loads the trained XGBoost model (models/xgb_model.joblib) and metadata.
- Validates requests/responses with Pydantic.
- Computes live SHAP feature attributions explaining whether Brent Crude
  or the USD/ZAR exchange rate drove the predicted fuel price change.
"""

import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "xgb_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"

app = FastAPI(
    title="SA Fuel & Macro-Economic Forecasting API",
    description="Predicts next-month South African Petrol 95 Inland price adjustments (cents/liter) with SHAP explainability.",
    version="1.0.0",
)

# Allow Streamlit Cloud & local dashboards to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global artifacts loaded at startup
model = None
explainer = None
metadata: Dict = {}


def load_artifacts() -> None:
    """Load trained XGBoost model, SHAP TreeExplainer, and metadata."""
    global model, explainer, metadata
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run `python -m src.train` first."
        )
    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)


load_artifacts()


class FuelPredictionRequest(BaseModel):
    """Pydantic schema validating the 16 strictly lagged macro features."""

    brent_lag1: float = Field(..., gt=0, description="Prior month avg Brent Crude (USD/bbl)", examples=[78.5])
    usdzar_lag1: float = Field(..., gt=0, description="Prior month avg USD/ZAR exchange rate", examples=[18.25])
    zar_per_bbl_lag1: float = Field(..., gt=0, description="Prior month avg Rand per barrel", examples=[1432.6])
    brent_mom_pct_lag1: float = Field(..., description="Prior month Brent MoM % change", examples=[2.4])
    usdzar_mom_pct_lag1: float = Field(..., description="Prior month USD/ZAR MoM % change", examples=[1.1])
    zar_per_bbl_diff_lag1: float = Field(..., description="Prior month Rand/bbl MoM diff", examples=[48.5])
    brent_roll3_mean: float = Field(..., gt=0, description="3-month rolling avg Brent (USD/bbl)", examples=[76.8])
    usdzar_roll3_mean: float = Field(..., gt=0, description="3-month rolling avg USD/ZAR", examples=[18.10])
    zar_per_bbl_roll3_mean: float = Field(..., gt=0, description="3-month rolling avg Rand/bbl", examples=[1390.1])
    zar_per_bbl_roll6_mean: float = Field(..., gt=0, description="6-month rolling avg Rand/bbl", examples=[1375.0])
    brent_volatility_lag1: float = Field(..., ge=0, description="Prior month Brent daily std", examples=[2.1])
    usdzar_volatility_lag1: float = Field(..., ge=0, description="Prior month USD/ZAR daily std", examples=[0.22])
    zar_per_bbl_roll3_std: float = Field(..., ge=0, description="3-month rolling std of Rand/bbl", examples=[45.0])
    fuel_change_lag1: float = Field(..., description="Prior month fuel price change (cents/L)", examples=[25.0])
    month_sin: float = Field(..., ge=-1.0, le=1.0, description="Cyclical month sine", examples=[0.5])
    month_cos: float = Field(..., ge=-1.0, le=1.0, description="Cyclical month cosine", examples=[0.866])


class FuelPredictionResponse(BaseModel):
    """Structured prediction response with SHAP macro driver attribution."""

    predicted_change_cents: float
    direction: str
    primary_driver: str
    brent_shap_impact: float
    usdzar_shap_impact: float
    other_shap_impact: float
    shap_breakdown: Dict[str, float]


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Health check endpoint for cloud container platforms."""
    return {
        "status": "healthy",
        "model_loaded": str(model is not None),
        "serving_model": metadata.get("serving_model", "xgboost"),
    }


@app.get("/model-info")
def model_info() -> Dict:
    """Return walk-forward backtest metrics and feature metadata."""
    if not metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    return metadata


@app.post("/predict", response_model=FuelPredictionResponse)
def predict_fuel_change(payload: FuelPredictionRequest) -> FuelPredictionResponse:
    """Predict next month's SA Petrol 95 Inland adjustment (cents/liter) with SHAP values."""
    if model is None or explainer is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    feature_cols = metadata.get("feature_cols", list(payload.model_dump().keys()))
    input_df = pd.DataFrame([payload.model_dump()])[feature_cols]

    # 1. Generate point prediction (cents/liter)
    pred = float(model.predict(input_df)[0])
    pred_rounded = round(pred, 2)

    if pred_rounded > 1.0:
        direction = "INCREASE"
    elif pred_rounded < -1.0:
        direction = "DECREASE"
    else:
        direction = "UNCHANGED"

    # 2. Compute SHAP values for this single prediction
    shap_vals = explainer.shap_values(input_df)
    shap_array = np.array(shap_vals).flatten()
    shap_breakdown = {
        col: round(float(val), 2) for col, val in zip(feature_cols, shap_array)
    }

    # 3. Aggregate SHAP impact by macro driver
    brent_impact = round(
        sum(v for k, v in shap_breakdown.items() if k.startswith("brent_")), 2
    )
    usdzar_impact = round(
        sum(v for k, v in shap_breakdown.items() if k.startswith("usdzar_")), 2
    )
    other_impact = round(
        sum(
            v
            for k, v in shap_breakdown.items()
            if not k.startswith("brent_") and not k.startswith("usdzar_")
        ),
        2,
    )

    # Identify dominant driver
    driver_magnitudes = {
        "Brent Crude Oil": abs(brent_impact),
        "USD/ZAR Exchange Rate": abs(usdzar_impact),
        "Combined Rand-per-Barrel & Seasonality": abs(other_impact),
    }
    primary_driver = max(driver_magnitudes, key=driver_magnitudes.get)

    return FuelPredictionResponse(
        predicted_change_cents=pred_rounded,
        direction=direction,
        primary_driver=primary_driver,
        brent_shap_impact=brent_impact,
        usdzar_shap_impact=usdzar_impact,
        other_shap_impact=other_impact,
        shap_breakdown=shap_breakdown,
    )