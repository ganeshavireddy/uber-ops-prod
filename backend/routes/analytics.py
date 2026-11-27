from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.core.security import Principal, get_current_principal, rate_limit_dependency
from backend.database.models import EvaluationResultRecord, IncidentRecord
from backend.database.session import get_db
from backend.services.analytics_service import analytics_service
from backend.services.demand_service import demand_service
from backend.services.telemetry_service import telemetry_service

router = APIRouter(tags=["Analytics"], dependencies=[Depends(rate_limit_dependency)])


@router.get("/api/v1/analytics/revenue")
async def get_revenue_analytics(
    top_n: int = Query(default=10, ge=1, le=36),
    hour: Optional[int] = Query(default=None, ge=0, le=23),
    weather: Optional[str] = Query(default=None),
    traffic: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    events: Optional[int] = Query(default=None, ge=0, le=100),
    _: Principal = Depends(get_current_principal),
):
    t = telemetry_service.get_live_telemetry()
    h = hour if hour is not None else t["hour"]
    w = weather if weather is not None else t["weather_condition"]
    tr = traffic if traffic is not None else t["traffic"]
    ev = events if events is not None else t["events"]

    zones = demand_service.get_citywide_predictions(
        hour=h, traffic=tr, weather=w, events=ev, day_of_week=t["day_of_week"]
    )
    by_rev = sorted(zones, key=lambda z: z["estimated_revenue"], reverse=True)
    return {
        "hour": h,
        "weather": w,
        "traffic": tr,
        "total_estimated_hourly_revenue": round(sum(z["estimated_revenue"] for z in zones), 2),
        "average_surge_multiplier": round(sum(z["surge_multiplier"] for z in zones) / max(1, len(zones)), 2),
        "top_5_revenue_zones": by_rev[:5],
        "zones": by_rev[:top_n],
    }


@router.get("/api/v1/analytics/surge")
async def get_surge_analytics(
    hour: Optional[int] = Query(default=None, ge=0, le=23),
    weather: Optional[str] = Query(default=None),
    _: Principal = Depends(get_current_principal),
):
    t = telemetry_service.get_live_telemetry()
    h = hour if hour is not None else t["hour"]
    w = weather if weather is not None else t["weather_condition"]
    zones = demand_service.get_citywide_predictions(
        hour=h, traffic=t["traffic"], weather=w, events=t["events"], day_of_week=t["day_of_week"]
    )
    return {
        "hour": h,
        "weather": w,
        "average_surge_multiplier": round(sum(z["surge_multiplier"] for z in zones) / max(1, len(zones)), 2),
        "surge_zones": [
            {
                "location_id": z["location_id"],
                "zone": z["zone"],
                "predicted_demand": z["predicted_demand"],
                "surge_multiplier": z["surge_multiplier"],
                "estimated_revenue": z["estimated_revenue"],
            }
            for z in zones
        ],
    }


@router.get("/api/v1/analytics/citywide")
async def get_citywide_analytics(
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

    data = analytics_service.get_citywide_analytics(
        hour=h, traffic=tr, weather=w, events=ev, day_of_week=t["day_of_week"]
    )
    data["weather_temp_c"] = t["weather_temp_c"]
    data["telemetry_source"] = t["source"]
    data["traffic_source"] = t["traffic_source"]
    return data


@router.get("/api/v1/analytics/incidents")
async def get_active_incidents(
    hour: Optional[int] = Query(default=None, ge=0, le=23),
    traffic: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    weather: Optional[str] = Query(default=None),
    events: Optional[int] = Query(default=None, ge=0, le=100),
    _: Principal = Depends(get_current_principal),
    db: Session = Depends(get_db),
):
    t = telemetry_service.get_live_telemetry()
    h = hour if hour is not None else t["hour"]
    tr = traffic if traffic is not None else t["traffic"]
    w = weather if weather is not None else t["weather_condition"]
    ev = events if events is not None else t["events"]

    detected = analytics_service.detect_active_incidents(hour=h, traffic=tr, weather=w, events=ev)
    for inc in detected:
        db.add(
            IncidentRecord(
                zone_id=inc["zone_id"],
                zone_name=inc["zone_name"],
                severity=inc["severity"],
                category=inc["category"],
                title=inc["title"],
                description=inc["description"],
                status="active",
                source="system_detector",
            )
        )
    db.commit()
    return {"count": len(detected), "incidents": detected}


@router.get("/api/v1/analytics/evaluation")
async def get_evaluation_summary(
    limit: int = Query(default=50, ge=1, le=200),
    _: Principal = Depends(get_current_principal),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(EvaluationResultRecord)
        .order_by(EvaluationResultRecord.created_at.desc(), EvaluationResultRecord.id.desc())
        .limit(limit)
        .all()
    )
    return {
        "count": len(rows),
        "results": [
            {
                "run_id": r.run_id,
                "scenario_id": r.scenario_id,
                "scenario_name": r.scenario_name,
                "retrieval_precision": r.retrieval_precision,
                "retrieval_recall": r.retrieval_recall,
                "faithfulness": r.faithfulness,
                "answer_relevance": r.answer_relevance,
                "tool_selection_accuracy": r.tool_selection_accuracy,
                "tool_success": r.tool_success,
                "task_completed": r.task_completed,
                "numerical_accurate": r.numerical_accurate,
                "latency_ms": r.latency_ms,
                "token_count": r.token_count,
                "estimated_cost_usd": r.estimated_cost_usd,
                "used_fallback": r.used_fallback,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ],
    }


@router.post("/api/v1/analytics/evaluation/run")
def trigger_evaluation_run(_: Principal = Depends(get_current_principal)):
    from ai_engine.evaluation.evaluator import run_evaluation_suite

    return run_evaluation_suite(persist=True)
