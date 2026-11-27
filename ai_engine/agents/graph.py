"""LangGraph StateGraph orchestrating Supervisor and 5 Specialist Agents with session isolation."""

import json
import time
from typing import Any, Dict, List, Optional
from langgraph.graph import END, StateGraph

from ai_engine.agents.specialists import (
    demand_agent_node,
    fleet_agent_node,
    knowledge_agent_node,
    revenue_agent_node,
    weather_traffic_agent_node,
)
from ai_engine.agents.state import OpsAgentState
from ai_engine.agents.supervisor import supervisor_aggregate_node, supervisor_plan_node
from ai_engine.mcp_client import OpsMCPClient
from backend.core.logging_config import logger
from backend.database.models import ConversationRecord
from backend.database.session import db_session_scope


def _route_next_agent(state: OpsAgentState) -> str:
    if state.get("intent") in ("unsupported", "rejected_injection"):
        return "supervisor_aggregate"
    queue = state.get("agent_queue", [])
    if not queue:
        return "supervisor_aggregate"
    return queue[0]


def build_ops_graph(mcp_client: Optional[OpsMCPClient] = None):
    client = mcp_client or OpsMCPClient()
    graph = StateGraph(OpsAgentState)

    graph.add_node("supervisor_plan", supervisor_plan_node)
    graph.add_node("weather_traffic_agent", lambda s: weather_traffic_agent_node(s, client))
    graph.add_node("demand_agent", lambda s: demand_agent_node(s, client))
    graph.add_node("fleet_agent", lambda s: fleet_agent_node(s, client))
    graph.add_node("revenue_agent", lambda s: revenue_agent_node(s, client))
    graph.add_node("knowledge_agent", lambda s: knowledge_agent_node(s, client))
    graph.add_node("supervisor_aggregate", supervisor_aggregate_node)

    graph.set_entry_point("supervisor_plan")

    routing_map = {
        "weather_traffic_agent": "weather_traffic_agent",
        "demand_agent": "demand_agent",
        "fleet_agent": "fleet_agent",
        "revenue_agent": "revenue_agent",
        "knowledge_agent": "knowledge_agent",
        "supervisor_aggregate": "supervisor_aggregate",
    }

    for node_name in [
        "supervisor_plan",
        "weather_traffic_agent",
        "demand_agent",
        "fleet_agent",
        "revenue_agent",
        "knowledge_agent",
    ]:
        graph.add_conditional_edges(node_name, _route_next_agent, routing_map)

    graph.add_edge("supervisor_aggregate", END)
    return graph.compile()


def load_session_history(session_id: str, limit: int = 8) -> List[Dict[str, str]]:
    """Strictly isolated per-session history loader."""
    try:
        with db_session_scope() as db:
            rows = (
                db.query(ConversationRecord)
                .filter(ConversationRecord.session_id == session_id)
                .order_by(ConversationRecord.created_at.desc(), ConversationRecord.id.desc())
                .limit(limit)
                .all()
            )
            history = []
            for row in reversed(rows):
                history.append({"role": "user", "content": row.query})
                history.append({"role": "assistant", "content": row.answer})
            return history
    except Exception as exc:
        logger.debug(f"Session history load skipped: {exc}")
        return []


def persist_conversation_turn(
    session_id: str,
    user_id: str,
    query: str,
    result_state: Dict[str, Any],
    latency_ms: float,
) -> None:
    try:
        llm_metrics = result_state.get("llm_metrics", {})
        structured = result_state.get("structured_report", {})
        with db_session_scope() as db:
            db.add(
                ConversationRecord(
                    session_id=session_id,
                    user_id=user_id,
                    role="assistant",
                    query=query,
                    answer=result_state.get("final_answer", ""),
                    structured_json=json.dumps(structured, default=str),
                    tools_used=json.dumps(result_state.get("tools_executed", []), default=str),
                    sources_json=json.dumps(structured.get("sources", []), default=str),
                    confidence=float(structured.get("confidence", 0.0)),
                    latency_ms=latency_ms,
                    token_count=int(llm_metrics.get("total_tokens", 0)),
                )
            )
    except Exception as exc:
        logger.warning(f"Failed to persist conversation turn: {exc}")


class OpsAgentOrchestrator:
    def __init__(self, mcp_client: Optional[OpsMCPClient] = None) -> None:
        self.mcp_client = mcp_client or OpsMCPClient()
        self.graph = build_ops_graph(self.mcp_client)

    def run(
        self,
        query: str,
        session_id: str = "default-session",
        user_id: str = "local-operator",
        context_overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        history = load_session_history(session_id)
        initial_state: OpsAgentState = {
            "query": query,
            "session_id": session_id,
            "user_id": user_id,
            "context_overrides": context_overrides or {},
            "chat_history": history,
        }
        final_state = self.graph.invoke(initial_state)
        total_ms = round((time.perf_counter() - start) * 1000.0, 2)
        persist_conversation_turn(
            session_id=session_id,
            user_id=user_id,
            query=query,
            result_state=final_state,
            latency_ms=total_ms,
        )
        return {
            "session_id": session_id,
            "intent": final_state.get("intent"),
            "selected_agents": final_state.get("selected_agents", []),
            "answer": final_state.get("final_answer", ""),
            "structured_report": final_state.get("structured_report", {}),
            "tools_executed": final_state.get("tools_executed", []),
            "validation_report": final_state.get("validation_report", {}),
            "llm_metrics": final_state.get("llm_metrics", {}),
            "total_latency_ms": total_ms,
            "errors": final_state.get("errors", []),
        }


_ORCHESTRATOR: Optional[OpsAgentOrchestrator] = None


def get_orchestrator() -> OpsAgentOrchestrator:
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None:
        _ORCHESTRATOR = OpsAgentOrchestrator()
    return _ORCHESTRATOR
