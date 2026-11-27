import datetime
import os
from typing import List
import joblib
import numpy as np
import pandas as pd
import pytz
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    from src.train_enhanced_model import FEATURE_COLUMNS, train_model
except ImportError:
    train_model = None
    FEATURE_COLUMNS = [
        "PULocationID",
        "hour",
        "hour_sin",
        "hour_cos",
        "day_of_week",
        "is_weekend",
        "traffic_congestion",
        "weather_main_Rain",
        "active_events",
    ]

app = FastAPI(title="Uber Ops Backend")

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

if not os.path.exists(MODEL_PATH):
    print("⚠️ Model file not found (Clean Deployment Detected). Training baseline model...")
    if train_model:
        try:
            train_model(model_path=MODEL_PATH)
        except Exception as e:
            print(f"❌ CRITICAL ERROR: Could not train model: {e}")
    else:
        print("❌ CRITICAL: Training script not found. Model cannot be generated.")

try:
    model = joblib.load(MODEL_PATH)
    print(f"🚀 System Online: Model loaded from {MODEL_PATH}")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    model = None


class PredictionRequest(BaseModel):
    location_id: int
    hour: int
    traffic: float
    weather: str
    events: int
    day_of_week: int = -1


class BatchPredictionRequest(BaseModel):
    items: List[PredictionRequest]


def _build_feature_df(items: List[PredictionRequest]) -> pd.DataFrame:
    nyc_now = datetime.datetime.now(pytz.timezone("America/New_York"))
    rows = []
    for req in items:
        dow = req.day_of_week if 0 <= req.day_of_week <= 6 else nyc_now.weekday()
        is_weekend = 1 if dow >= 5 else 0
        is_rain = 1 if req.weather.strip().lower() in {"rain", "snow", "storm", "mist"} else 0
        rows.append(
            {
                "PULocationID": int(req.location_id),
                "hour": int(req.hour),
                "hour_sin": float(np.sin(2 * np.pi * req.hour / 24.0)),
                "hour_cos": float(np.cos(2 * np.pi * req.hour / 24.0)),
                "day_of_week": int(dow),
                "is_weekend": int(is_weekend),
                "traffic_congestion": float(req.traffic),
                "weather_main_Rain": int(is_rain),
                "active_events": int(req.events),
            }
        )
    return pd.DataFrame(rows)[FEATURE_COLUMNS]


@app.get("/")
def health_check():
    """Simple health check to verify backend is running."""
    return {"status": "active", "model_loaded": model is not None}


@app.post("/predict")
def predict_demand(request: PredictionRequest):
    """Predicts ride demand for a single zone and hour."""
    if not model:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    try:
        input_data = _build_feature_df([request])
        prediction = model.predict(input_data)
        return {"prediction": max(1, int(round(prediction[0])))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch")
def predict_demand_batch(request: BatchPredictionRequest):
    """Batch prediction endpoint for zone heatmaps and 24-hour forecasts."""
    if not model:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
    if not request.items:
        return {"predictions": []}

    try:
        input_data = _build_feature_df(request.items)
        preds = model.predict(input_data)
        return {"predictions": [max(1, int(round(p))) for p in preds]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")
