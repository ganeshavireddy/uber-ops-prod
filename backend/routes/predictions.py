from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from backend.core.security import Principal, get_current_principal, rate_limit_dependency
from backend.schemas.api import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    Forecast24hResponse,
    HotspotsResponse,
    ZonePredictionRequest,
    ZonePredictionResponse,
)
from backend.services.demand_service import demand_service
from backend.services.telemetry_service import telemetry_service

router = APIRouter(tags=["Predictions"], dependencies=[Depends(rate_limit_dependency)])


@router.post("/api/v1/predictions/zone", response_model=ZonePredictionResponse)
async def predict_zone_v1(
    req: ZonePredictionRequest,
    _: Principal = Depends(get_current_principal),
):
    try:
        return demand_service.predict_zone(
            location_id=req.location_id,
            hour=req.hour,
            traffic=req.traffic,
            weather=req.weather,
            events=req.events,
            day_of_week=req.day_of_week,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/api/v1/predictions/batch", response_model=BatchPredictionResponse)
async def predict_batch_v1(
    req: BatchPredictionRequest,
    _: Principal = Depends(get_current_principal),
):
    try:
        preds = demand_service.predict_batch([item.model_dump() for item in req.items])
        return BatchPredictionResponse(predictions=preds)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/api/v1/forecasts/24h", response_model=Forecast24hResponse)
async def get_24h_forecast_v1(
    location_id: int = Query(default=230, ge=1, le=300),
    weather: str = Query(default="Clear"),
    events: int = Query(default=0, ge=0, le=100),
    day_of_week: int = Query(default=-1, ge=-1, le=6),
    _: Principal = Depends(get_current_principal),
):
    try:
        return demand_service.get_24h_forecast(
            location_id=location_id,
            weather=weather,
            events=events,
            day_of_week=day_of_week,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/api/v1/predictions/hotspots", response_model=HotspotsResponse)
async def get_hotspots_v1(
    top_n: int = Query(default=5, ge=1, le=36),
    hour: Optional[int] = Query(default=None, ge=0, le=23),
    traffic: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    weather: Optional[str] = Query(default=None),
    events: Optional[int] = Query(default=None, ge=0, le=100),
    _: Principal = Depends(get_current_principal),
):
    t = telemetry_service.get_live_telemetry()
    h = hour if hour is not None else t["hour"]
    tr = traffic if traffic is not None else t["traffic"]
    w = weather if weather is not None else t["weather_condition"]
    ev = events if events is not None else t["events"]

    zones = demand_service.get_citywide_predictions(
        hour=h, traffic=tr, weather=w, events=ev, day_of_week=t["day_of_week"]
    )
    return {
        "hour": h,
        "weather": w,
        "traffic": tr,
        "events": ev,
        "hotspots": zones[:top_n],
    }
