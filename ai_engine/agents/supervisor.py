"""Supervisor intent classifier and response aggregator for LangGraph."""

import json
import re
from typing import Any, Dict, List

from ai_engine.llm.llm_provider import LLMProvider
from ai_engine.llm.prompts import OPS_SYSTEM_PROMPT, build_grounded_user_prompt
from ai_engine.llm.structured_output import build_grounded_report
from ai_engine.rag.citation_validator import validate_citations_and_numbers
from ai_engine.agents.state import OpsAgentState
from backend.core.security import contains_prompt_injection, sanitize_user_query
from backend.services.zones import ZONE_LOCATIONS


def classify_intent_and_agents(query: str) -> Dict[str, Any]:
    """Select ONLY the specialist agents relevant to the operational query."""
    q = (query or "").lower()
    agents: List[str] = []

    if any(w in q for w in ("demand", "forecast", "hotspot", "next", "hour", "zone", "midtown", "jfk", "laguardia", "times square", "predict", "busy", "report")):
        agents.append("demand_agent")
    if any(w in q for w in ("driver", "fleet", "deploy", "rebalance", "supply", "shortage", "undersupplied", "reposition", "dispatch", "jfk", "airport")):
        agents.append("fleet_agent")
    if any(w in q for w in ("weather", "rain", "snow", "storm", "traffic", "congestion", "event", "incident", "risk", "delay", "next")):
        agents.append("weather_traffic_agent")
    if any(w in q for w in ("revenue", "surge", "pricing", "fare", "money", "earnings", "tonight", "yield")):
        agents.append("revenue_agent")
    if any(w in q for w in ("why", "how", "policy", "sop", "safety", "protocol", "recommend", "strategy", "playbook", "deploy", "report", "rain", "traffic")):
        agents.append("knowledge_agent")

    # Unsupported / off-topic query check
    ops_keywords = {
        "nyc", "uber", "ride", "demand", "driver", "fleet", "zone", "midtown", "jfk", "lga", "laguardia",
        "times square", "traffic", "weather", "rain", "snow", "surge", "revenue", "event", "forecast",
        "hotspot", "dispatch", "rebalance", "supply", "congestion", "airport", "brooklyn", "manhattan",
        "queens", "bronx", "harlem", "chelsea", "village", "fidi", "financial", "policy", "safety", "report",
    }
    if not agents:
        if any(k in q for k in ops_keywords):
            agents = ["demand_agent", "knowledge_agent"]
        else:
            return {"intent": "unsupported", "selected_agents": []}

    # Deduplicate preserving deterministic order
    ordered = []
    for a in ["weather_traffic_agent", "demand_agent", "fleet_agent", "revenue_agent", "knowledge_agent"]:
        if a in agents and a not in ordered:
            ordered.append(a)

    return {"intent": "operational_analysis", "selected_agents": ordered}


def supervisor_plan_node(state: OpsAgentState) -> OpsAgentState:
    clean_query = sanitize_user_query(state.get("query", ""))
    if contains_prompt_injection(clean_query):
        return {
            "query": clean_query,
            "intent": "rejected_injection",
            "selected_agents": [],
            "agent_queue": [],
            "errors": state.get("errors", []) + ["Prompt injection attempt blocked by Supervisor security policy."],
        }

    plan = classify_intent_and_agents(clean_query)
    return {
        "query": clean_query,
        "intent": plan["intent"],
        "selected_agents": plan["selected_agents"],
        "agent_queue": list(plan["selected_agents"]),
        "tools_executed": state.get("tools_executed", []),
        "rag_sources": state.get("rag_sources", []),
        "operational_risks": state.get("operational_risks", []),
        "errors": state.get("errors", []),
    }


def _build_deterministic_summary(state: OpsAgentState) -> str:
    demand = state.get("demand_findings", {})
    fleet = state.get("fleet_findings", {})
    wt = state.get("weather_traffic_findings", {})
    rev = state.get("revenue_findings", {})
    kb = state.get("knowledge_findings", {})

    bullets = []
    if wt:
        w = wt.get("weather", {})
        t_pct = wt.get("traffic_pct", int(float(wt.get("traffic", 0.5)) * 100))
        ev = wt.get("events", 0)
        bullets.append(
            f"- **Conditions:** NYC weather is **{w.get('condition', 'Clear')}**, traffic congestion is **{t_pct}%**, and **{ev}** active events are logged."
        )
    if demand:
        hotspots = demand.get("hotspots", [])[:5]
        if hotspots:
            hs_text = ", ".join(f"{z['zone']} ({z['predicted_demand']} rides/hr)" for z in hotspots)
            bullets.append(f"- **Top Demand Zones:** {hs_text}.")
        fw = demand.get("forecast_window", [])
        if fw:
            fw_text = ", ".join(f"{f['hour']:02d}:00 -> {f['predicted_demand']} rides/hr" for f in fw)
            bullets.append(f"- **Next-Hours Trajectory ({fw[0].get('zone', 'Focus Zone')}):** {fw_text}.")
    if fleet:
        reb = fleet.get("fleet_rebalance", {})
        recs = reb.get("recommendations", [])[:3]
        if recs:
            rec_text = "; ".join(
                f"Move {r['drivers_to_move']} drivers {r['from_zone']} -> {r['to_zone']} ({r['distance_km']} km, -{r['estimated_unmet_reduction']} unmet)"
                for r in recs
            )
            bullets.append(f"- **Fleet Rebalancing (Simulated Supply / Requires Operator Approval):** {rec_text}.")
        else:
            summary = fleet.get("fleet_status", {}).get("summary", {})
            bullets.append(
                f"- **Fleet Balance (Simulated Supply):** Unmet demand is **{summary.get('total_unmet_demand', 0)}** rides/hr across **{summary.get('undersupplied_zone_count', 0)}** undersupplied zones."
            )
    if rev:
        bullets.append(
            f"- **Revenue & Surge:** Estimated citywide hourly revenue is **${rev.get('total_estimated_hourly_revenue', 0):,.2f}** at average **{rev.get('average_surge_multiplier', 1.0)}x** surge."
        )
    if kb and kb.get("sources"):
        cites = ", ".join(f"[{s['id']}]" for s in kb["sources"][:3])
        bullets.append(f"- **Supporting SOPs:** {cites}.")

    return "\n".join(bullets) if bullets else "Operational analysis complete."


def _collect_verified_numbers(state: OpsAgentState) -> List[float]:
    nums: List[float] = []
    wt = state.get("weather_traffic_findings", {})
    if wt:
        nums.extend([float(wt.get("traffic", 0)), float(wt.get("traffic_pct", 0)), float(wt.get("events", 0))])
    for z in state.get("demand_findings", {}).get("hotspots", []):
        nums.extend([float(z["predicted_demand"]), float(z.get("surge_multiplier", 1.0)), float(z.get("estimated_revenue", 0))])
    for f in state.get("demand_findings", {}).get("forecast_window", []):
        nums.append(float(f["predicted_demand"]))
    reb = state.get("fleet_findings", {}).get("fleet_rebalance", {})
    for r in reb.get("recommendations", []):
        nums.extend([float(r["drivers_to_move"]), float(r["distance_km"]), float(r["estimated_unmet_reduction"])])
    rev = state.get("revenue_findings", {})
    if rev:
        nums.extend([float(rev.get("total_estimated_hourly_revenue", 0)), float(rev.get("average_surge_multiplier", 1.0))])
    return nums


def supervisor_aggregate_node(state: OpsAgentState) -> OpsAgentState:
    intent = state.get("intent", "operational_analysis")
    query = state.get("query", "")

    if intent == "rejected_injection":
        msg = "Request blocked: potential prompt-injection pattern detected. Please rephrase with operational questions only."
        report = build_grounded_report(query=query, summary=msg, tool_outputs={}, sources=[], confidence=1.0)
        return {
            "final_answer": msg,
            "structured_report": report.model_dump(),
            "llm_metrics": {"used_fallback": False, "latency_ms": 0.0, "total_tokens": 0, "estimated_cost_usd": 0.0},
        }

    if intent == "unsupported":
        msg = (
            "I am specialized for NYC Uber Operations (ride demand, 36 NYC zones, traffic/weather impacts, "
            "surge pricing, revenue projections, and fleet rebalancing). I cannot answer unrelated requests."
        )
        report = build_grounded_report(query=query, summary=msg, tool_outputs={}, sources=[], confidence=0.95)
        return {
            "final_answer": msg,
            "structured_report": report.model_dump(),
            "llm_metrics": {"used_fallback": False, "latency_ms": 0.0, "total_tokens": 0, "estimated_cost_usd": 0.0},
        }

    fallback_summary = _build_deterministic_summary(state)
    sources = state.get("rag_sources", [])
    rag_block = "\n\n".join(f"[{s['id']}] {s['title']}: {s['content']}" for s in sources) or "No SOPs retrieved."

    verified_payload = {
        "weather_traffic": state.get("weather_traffic_findings", {}),
        "demand": state.get("demand_findings", {}),
        "fleet": state.get("fleet_findings", {}),
        "revenue": state.get("revenue_findings", {}),
    }

    messages: List[Dict[str, str]] = [{"role": "system", "content": OPS_SYSTEM_PROMPT}]
    for h in (state.get("chat_history") or [])[-4:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            messages.append({"role": h["role"], "content": h["content"]})

    messages.append(
        {
            "role": "user",
            "content": build_grounded_user_prompt(
                user_query=query,
                verified_telemetry_json=json.dumps(verified_payload.get("weather_traffic", {}), default=str),
                rag_context_block=rag_block,
                agent_findings_json=json.dumps(verified_payload, default=str)[:4500],
            ),
        }
    )

    llm = LLMProvider()
    llm_res = llm.invoke(messages=messages, temperature=0.2, fallback_text=fallback_summary)
    answer_text = llm_res.content

    validation = validate_citations_and_numbers(
        answer_text=answer_text,
        retrieved_docs=sources,
        verified_numbers=_collect_verified_numbers(state),
    )

    tool_outputs = {
        "hotspots": state.get("demand_findings", {}).get("hotspots", []),
        "citywide_demand": state.get("demand_findings", {}).get("citywide_demand", []),
        "forecast_window": state.get("demand_findings", {}).get("forecast_window", []),
        "fleet_rebalance": state.get("fleet_findings", {}).get("fleet_rebalance", {}),
        "operational_risks": state.get("operational_risks", []),
        "estimated_revenue_impact": state.get("revenue_findings", {}).get("total_estimated_hourly_revenue", 0.0),
    }

    confidence = 0.9 if not llm_res.used_fallback else 0.78
    if state.get("errors"):
        confidence = max(0.45, confidence - 0.15)

    structured = build_grounded_report(
        query=query,
        summary=answer_text,
        tool_outputs=tool_outputs,
        sources=[
            {"id": s["id"], "title": s["title"], "category": s["category"], "score": s.get("score", 0.0)}
            for s in sources
        ],
        confidence=confidence,
    )

    return {
        "final_answer": answer_text,
        "validation_report": validation,
        "structured_report": structured.model_dump(),
        "llm_metrics": {
            "provider": llm_res.provider,
            "model": llm_res.model,
            "latency_ms": llm_res.latency_ms,
            "total_tokens": llm_res.total_tokens,
            "estimated_cost_usd": llm_res.estimated_cost_usd,
            "used_fallback": llm_res.used_fallback,
            "error": llm_res.error,
        },
    }
