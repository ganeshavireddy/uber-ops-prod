"""LangGraph state definition for the Uber Ops AI multi-agent workflow."""

from typing import Any, Dict, List, Optional, TypedDict


class OpsAgentState(TypedDict, total=False):
    query: str
    session_id: str
    user_id: str
    context_overrides: Dict[str, Any]
    chat_history: List[Dict[str, str]]
    intent: str
    selected_agents: List[str]
    agent_queue: List[str]
    telemetry: Dict[str, Any]
    demand_findings: Dict[str, Any]
    fleet_findings: Dict[str, Any]
    weather_traffic_findings: Dict[str, Any]
    revenue_findings: Dict[str, Any]
    knowledge_findings: Dict[str, Any]
    tools_executed: List[Dict[str, Any]]
    rag_sources: List[Dict[str, Any]]
    operational_risks: List[str]
    validation_report: Dict[str, Any]
    structured_report: Dict[str, Any]
    final_answer: str
    llm_metrics: Dict[str, Any]
    errors: List[str]
