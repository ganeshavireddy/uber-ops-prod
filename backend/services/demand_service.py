import datetime
import os
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
import pytz

from backend.core.logging_config import logger
from backend.services.telemetry_service import telemetry_service
from backend.services.zones import ZONE_LOCATIONS, resolve_zone_id

try:
    from backend.src.train_enhanced_model import FEATURE_COLUMNS, train_model
except ImportError:
    from src.train_enhanced_model import FEATURE_COLUMNS, train_model

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BACKEND_DIR, "model.pkl")
BASE_FARE_USD = 25.0


class DemandService:
    """Handles ML demand prediction, surge estimation, 24h forecasts, and citywide hotspots."""

    def __init__(self) -> None:
        self._model = None

    def load_or_train_model(self) -> bool:
        if self._model is not None:
            return True
        if not os.path.exists(MODEL_PATH):
            logger.warning("model.pkl not found; training baseline RandomForest model...")
            train_model(model_path=MODEL_PATH)
        try:
            self._model = joblib.load(MODEL_PATH)
            if hasattr(self._model, "n_jobs"):
                self._model.n_jobs = 1
            logger.info(f"Loaded ML model from {MODEL_PATH}")
            return True
        except Exception as exc:
            logger.error(f"Failed to load ML model: {exc}")
            self._model = None
            return False

    @property
    def is_model_loaded(self) -> bool:
        return self._model is not None

    @staticmethod
    def calculate_surge(hour: int, weather: str, demand: Optional[int] = None) -> float:
        surge = 1.0
        if str(weather).strip().lower() in {"rain", "snow", "storm"}:
            surge = 1.5
        if hour >= 22 or hour < 4:
            surge = max(surge, 2.0)
        if demand is not None and demand >= 220:
            surge = max(surge, 1.75)
        return round(surge, 2)

    @staticmethod
    def _build_features(items: List[Dict[str, Any]]) -> pd.DataFrame:
        nyc_now = datetime.datetime.now(pytz.timezone("America/New_York"))
        rows = []
        for item in items:
            dow = int(item.get("day_of_week", -1))
            if not (0 <= dow <= 6):
                dow = nyc_now.weekday()
            is_weekend = 1 if dow >= 5 else 0
            weather = str(item.get("weather", "Clear")).strip().lower()
            is_rain = 1 if weather in {"rain", "snow", "storm", "mist"} else 0
            hour = int(item["hour"])
            rows.append(
                {
                    "PULocationID": int(item["location_id"]),
                    "hour": hour,
                    "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
                    "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
                    "day_of_week": dow,
                    "is_weekend": is_weekend,
                    "traffic_congestion": float(item.get("traffic", 0.5)),
                    "weather_main_Rain": is_rain,
                    "active_events": int(item.get("events", 0)),
                }
            )
        return pd.DataFrame(rows)[FEATURE_COLUMNS]

    def predict_batch(self, items: List[Dict[str, Any]]) -> List[int]:
        if not items:
            return []
        if not self.load_or_train_model():
            raise RuntimeError("ML model is unavailable.")
        df = self._build_features(items)
        preds = self._model.predict(df)
        return [max(1, int(round(p))) for p in preds]

    def predict_zone(
        self,
        location_id: int,
        hour: int,
        traffic: float,
        weather: str,
        events: int,
        day_of_week: int = -1,
    ) -> Dict[str, Any]:
        loc_id = resolve_zone_id(location_id)
        pred = self.predict_batch(
            [
                {
                    "location_id": loc_id,
                    "hour": hour,
                    "traffic": traffic,
                    "weather": weather,
                    "events": events,
                    "day_of_week": day_of_week,
                }
            ]
        )[0]
        surge = self.calculate_surge(hour, weather, pred)
        revenue = round(pred * BASE_FARE_USD * surge, 2)
        zone_name = ZONE_LOCATIONS.get(loc_id, ("Unknown Zone", 0, 0))[0]
        return {
            "location_id": loc_id,
            "zone": zone_name,
            "hour": hour,
            "prediction": pred,
            "surge_multiplier": surge,
            "estimated_revenue": revenue,
            "source": "ml_model",
        }

    def get_citywide_predictions(
        self,
        hour: int,
        traffic: float,
        weather: str,
        events: int,
        day_of_week: int = -1,
    ) -> List[Dict[str, Any]]:
        cache_key = f"citywide:{hour}:{round(traffic, 2)}:{weather}:{events}:{day_of_week}"
        cached = telemetry_service.get_json(cache_key)
        if cached and "zones" in cached:
            return cached["zones"]

        zone_ids = sorted(ZONE_LOCATIONS.keys())
        items = [
            {
                "location_id": zid,
                "hour": hour,
                "traffic": traffic,
                "weather": weather,
                "events": events,
                "day_of_week": day_of_week,
            }
            for zid in zone_ids
        ]
        preds = self.predict_batch(items)
        results = []
        for zid, pred in zip(zone_ids, preds):
            name, lat, lon = ZONE_LOCATIONS[zid]
            surge = self.calculate_surge(hour, weather, pred)
            results.append(
                {
                    "location_id": zid,
                    "zone": name,
                    "lat": lat,
                    "lon": lon,
                    "predicted_demand": pred,
                    "surge_multiplier": surge,
                    "estimated_revenue": round(pred * BASE_FARE_USD * surge, 2),
                }
            )
        results.sort(key=lambda x: x["predicted_demand"], reverse=True)
        telemetry_service.set_json(cache_key, {"zones": results}, ttl_seconds=60)
        return results

    def get_24h_forecast(
        self,
        location_id: int,
        weather: str = "Clear",
        events: int = 0,
        day_of_week: int = -1,
    ) -> Dict[str, Any]:
        loc_id = resolve_zone_id(location_id)
        items = []
        for h in range(24):
            traf = telemetry_service._simulated_traffic_for_hour(h)
            items.append(
                {
                    "location_id": loc_id,
                    "hour": h,
                    "traffic": traf,
                    "weather": weather,
                    "events": events,
                    "day_of_week": day_of_week,
                }
            )
        preds = self.predict_batch(items)
        forecast = []
        for h, pred, item in zip(range(24), preds, items):
            surge = self.calculate_surge(h, weather, pred)
            forecast.append(
                {
                    "hour": h,
                    "predicted_demand": pred,
                    "surge_multiplier": surge,
                    "estimated_revenue": round(pred * BASE_FARE_USD * surge, 2),
                    "traffic_assumed": round(item["traffic"], 2),
                }
            )
        peak = max(forecast, key=lambda x: x["predicted_demand"])
        return {
            "location_id": loc_id,
            "zone": ZONE_LOCATIONS[loc_id][0],
            "weather": weather,
            "events": events,
            "forecast": forecast,
            "peak_hour": peak["hour"],
            "peak_demand": peak["predicted_demand"],
        }


demand_service = DemandService()
