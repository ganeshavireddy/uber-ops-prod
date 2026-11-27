from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.core.security import Principal, get_current_principal, rate_limit_dependency, require_role
from backend.database.models import FleetRecommendationRecord
from backend.database.session import get_db
from backend.schemas.api import FleetRebalanceRequest
from backend.services.fleet_optimizer import fleet_optimizer
from backend.services.telemetry_service import telemetry_service

router = APIRouter(tags=["Fleet Management"], dependencies=[Depends(rate_limit_dependency)])


@router.get("/api/v1/fleet/status")
async def get_fleet_status(
    hour: Optional[int] = Query(default=None, ge=0, le=23),
    traffic: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    weather: Optional[str] = Query(default=None),
    events: Optional[int] = Query(default=None, ge=0, le=100),
    _: Principal = Depends(get_current_principal),
):
    t = telemetry_service.get_live_telemetry()
    return fleet_optimizer.analyze_fleet_status(
        hour=hour if hour is not None else t["hour"],
        traffic=traffic if traffic is not None else t["traffic"],
        weather=weather if weather is not None else t["weather_condition"],
        events=events if events is not None else t["events"],
        day_of_week=t["day_of_week"],
    )


@router.post("/api/v1/fleet/rebalance")
async def post_fleet_rebalance(
    req: FleetRebalanceRequest,
    principal: Principal = Depends(require_role("operator", "admin")),
    db: Session = Depends(get_db),
):
    if req.approve_batch_id:
        rows = (
            db.query(FleetRecommendationRecord)
            .filter(FleetRecommendationRecord.batch_id == req.approve_batch_id)
            .all()
        )
        if not rows:
            raise HTTPException(status_code=404, detail=f"Batch {req.approve_batch_id} not found")
        for r in rows:
            r.approval_status = "approved_by_operator"
            r.approved_by = principal.subject
        db.commit()
        return {
            "batch_id": req.approve_batch_id,
            "approval_status": "approved_by_operator",
            "approved_by": principal.subject,
            "updated_count": len(rows),
        }

    plan = fleet_optimizer.recommend_rebalancing(
        hour=req.hour,
        traffic=req.traffic,
        weather=req.weather,
        events=req.events,
        method=req.method,
    )
    for rec in plan["recommendations"]:
        db.add(
            FleetRecommendationRecord(
                batch_id=plan["batch_id"],
                from_zone_id=rec["from_zone_id"],
                from_zone_name=rec["from_zone"],
                to_zone_id=rec["to_zone_id"],
                to_zone_name=rec["to_zone"],
                drivers_to_move=rec["drivers_to_move"],
                distance_km=rec["distance_km"],
                estimated_unmet_reduction=rec["estimated_unmet_reduction"],
                explanation=rec["explanation"],
                approval_status="pending_operator_approval",
            )
        )
    db.commit()
    return plan


@router.get("/api/v1/fleet/recommendations")
async def get_fleet_recommendations(
    limit: int = Query(default=20, ge=1, le=100),
    _: Principal = Depends(get_current_principal),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(FleetRecommendationRecord)
        .order_by(FleetRecommendationRecord.created_at.desc(), FleetRecommendationRecord.id.desc())
        .limit(limit)
        .all()
    )
    return {
        "count": len(rows),
        "recommendations": [
            {
                "id": r.id,
                "batch_id": r.batch_id,
                "from_zone_id": r.from_zone_id,
                "from_zone": r.from_zone_name,
                "to_zone_id": r.to_zone_id,
                "to_zone": r.to_zone_name,
                "drivers_to_move": r.drivers_to_move,
                "distance_km": r.distance_km,
                "estimated_unmet_reduction": r.estimated_unmet_reduction,
                "explanation": r.explanation,
                "approval_status": r.approval_status,
                "approved_by": r.approved_by,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ],
    }
