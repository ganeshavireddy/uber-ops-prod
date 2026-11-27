import time
from fastapi import APIRouter, Depends
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.database.models import ConversationRecord, EvaluationResultRecord, ToolExecutionLog
from backend.database.session import get_db
from backend.services.demand_service import demand_service
from backend.services.telemetry_service import telemetry_service

router = APIRouter(tags=["Monitoring"])
_START_TIME = time.time()


@router.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": get_settings().app_name,
        "version": get_settings().app_version,
        "uptime_seconds": round(time.time() - _START_TIME, 2),
    }


@router.get("/ready")
async def ready(db: Session = Depends(get_db)):
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    return {
        "ready": demand_service.is_model_loaded and db_ok,
        "model_loaded": demand_service.is_model_loaded,
        "database_connected": db_ok,
        "redis_connected": telemetry_service.is_redis_healthy(),
    }


@router.get("/metrics")
async def metrics(db: Session = Depends(get_db)):
    total_chats = db.query(func.count(ConversationRecord.id)).scalar() or 0
    total_tools = db.query(func.count(ToolExecutionLog.id)).scalar() or 0
    success_tools = (
        db.query(func.count(ToolExecutionLog.id))
        .filter(ToolExecutionLog.status == "success")
        .scalar()
        or 0
    )
    avg_latency = db.query(func.avg(ConversationRecord.latency_ms)).scalar() or 0.0
    total_evals = db.query(func.count(EvaluationResultRecord.id)).scalar() or 0

    return {
        "uptime_seconds": round(time.time() - _START_TIME, 2),
        "model_loaded": demand_service.is_model_loaded,
        "redis_connected": telemetry_service.is_redis_healthy(),
        "total_agent_conversations": int(total_chats),
        "total_mcp_tool_calls": int(total_tools),
        "mcp_tool_success_rate": round(success_tools / max(1, total_tools), 3) if total_tools else 1.0,
        "avg_agent_latency_ms": round(float(avg_latency), 2),
        "total_evaluation_runs": int(total_evals),
    }
