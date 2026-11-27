import json
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ai_engine.agents.graph import get_orchestrator
from ai_engine.mcp_client import OpsMCPClient
from backend.core.security import Principal, get_current_principal, rate_limit_dependency, require_role
from backend.database.models import ConversationRecord, ToolExecutionLog
from backend.database.session import get_db
from backend.schemas.api import AgentAnalyzeRequest, AgentChatRequest, AgentExecuteToolRequest

router = APIRouter(tags=["AI Agent"], dependencies=[Depends(rate_limit_dependency)])


@router.post("/api/v1/agent/chat")
def agent_chat(
    req: AgentChatRequest,
    principal: Principal = Depends(get_current_principal),
):
    orchestrator = get_orchestrator()
    overrides = {}
    if req.hour is not None:
        overrides["hour"] = req.hour
    if req.pickup_zone:
        overrides["pickup_zone"] = req.pickup_zone
    if req.dropoff_zone:
        overrides["dropoff_zone"] = req.dropoff_zone
    if req.weather:
        overrides["weather"] = req.weather
    if req.traffic is not None:
        overrides["traffic"] = req.traffic
    if req.events is not None:
        overrides["events"] = req.events

    return orchestrator.run(
        query=req.query,
        session_id=req.session_id,
        user_id=principal.subject,
        context_overrides=overrides,
    )


@router.post("/api/v1/agent/analyze")
def agent_analyze(
    req: AgentAnalyzeRequest,
    principal: Principal = Depends(get_current_principal),
):
    focus = f" focusing on {req.focus_zone}" if req.focus_zone else ""
    query = (
        f"Analyze NYC ride demand for the next {req.horizon_hours} hours{focus} "
        "and recommend where to deploy drivers."
    )
    orchestrator = get_orchestrator()
    overrides = {"pickup_zone": req.focus_zone} if req.focus_zone else {}
    return orchestrator.run(
        query=query,
        session_id=req.session_id,
        user_id=principal.subject,
        context_overrides=overrides,
    )


@router.get("/api/v1/agent/history")
async def agent_history(
    session_id: str = Query(..., min_length=1, max_length=128),
    limit: int = Query(default=20, ge=1, le=100),
    _: Principal = Depends(get_current_principal),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(ConversationRecord)
        .filter(ConversationRecord.session_id == session_id)
        .order_by(ConversationRecord.created_at.desc(), ConversationRecord.id.desc())
        .limit(limit)
        .all()
    )
    return {
        "session_id": session_id,
        "count": len(rows),
        "history": [
            {
                "id": r.id,
                "query": r.query,
                "answer": r.answer,
                "confidence": r.confidence,
                "latency_ms": r.latency_ms,
                "token_count": r.token_count,
                "tools_used": json.loads(r.tools_used) if r.tools_used else [],
                "sources": json.loads(r.sources_json) if r.sources_json else [],
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in reversed(rows)
        ],
    }


@router.post("/api/v1/agent/execute")
async def agent_execute_tool(
    req: AgentExecuteToolRequest,
    _: Principal = Depends(require_role("operator", "admin")),
):
    client = OpsMCPClient()
    result = await client.call_tool_async(
        tool_name=req.tool_name,
        arguments=req.arguments,
        session_id=req.session_id,
        agent_name="api_execute",
    )
    return {"tool_name": req.tool_name, "session_id": req.session_id, "result": result}


@router.get("/api/v1/agent/tool-logs")
async def agent_tool_logs(
    limit: int = Query(default=50, ge=1, le=200),
    _: Principal = Depends(get_current_principal),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(ToolExecutionLog)
        .order_by(ToolExecutionLog.created_at.desc(), ToolExecutionLog.id.desc())
        .limit(limit)
        .all()
    )
    return {
        "count": len(rows),
        "logs": [
            {
                "id": r.id,
                "request_id": r.request_id,
                "session_id": r.session_id,
                "agent_name": r.agent_name,
                "tool_name": r.tool_name,
                "status": r.status,
                "latency_ms": r.latency_ms,
                "error_message": r.error_message,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ],
    }
