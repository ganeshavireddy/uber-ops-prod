"""Specialist LangGraph agents that invoke real MCP tools and Hybrid RAG."""

import re
from typing import Any, Dict, List

from ai_engine.agents.state import OpsAgentState
from ai_engine.mcp_client import OpsMCPClient
from ai_engine.rag.hybrid_retriever import get_hybrid_retriever
from backend.services.zones import ZONE_LOCATIONS, resolve_zone_id


def _extract_focus_zone_id(query: str, overrides: Dict[str, Any]) -> int:
    if overrides.get("pickup_zone"):
        return resolve_zone_id(overrides["pickup_zone"])
    low = (query or "").lower()
    for zid, (name, _, _) in ZONE_LOCATIONS.items():
        if name.lower() in low:
            return zid
    if "jfk" in low:
        return 132
    if "lga" in low or "laguardia" in low:
        return 138
    if "midtown" in low:
        return 161
    return 230


def _pop_queue(state: OpsAgentState, current: str) -> List[str]:
    q = list(state.get("agent_queue", []))
    if q and q[0] == current:
        return q[1:]
    return [x for x in q if x != current]


def weather_traffic_agent_node(state: OpsAgentState, mcp_client: OpsMCPClient) -> OpsAgentState:
    sid = state.get("session_id")
    overrides = state.get("context_overrides", {})
    tools_log = list(state.get("tools_executed", []))
    risks = list(state.get("operational_risks", []))
    errors = list(state.get("errors", []))

    weather_res = mcp_client.call_tool("get_live_weather", {}, session_id=sid, agent_name="weather_traffic_agent")
    traffic_res = mcp_client.call_tool("get_live_traffic", {}, session_id=sid, agent_name="weather_traffic_agent")
    events_res = mcp_client.call_tool("get_active_events", {}, session_id=sid, agent_name="weather_traffic_agent")

    tools_log.extend(
        [
            {"agent": "weather_traffic_agent", "tool": "get_live_weather", "status": "error" if weather_res.get("error") else "success"},
            {"agent": "weather_traffic_agent", "tool": "get_live_traffic", "status": "error" if traffic_res.get("error") else "success"},
            {"agent": "weather_traffic_agent", "tool": "get_active_events", "status": "error" if events_res.get("error") else "success"},
        ]
    )

    for res in (weather_res, traffic_res, events_res):
        if res.get("error"):
            errors.append(res["error"])

    weather = weather_res.get("weather", {"condition": "Clear", "temp_c": 15.0})
    if overrides.get("weather"):
        weather["condition"] = overrides["weather"]

    traffic = float(overrides["traffic"]) if overrides.get("traffic") is not None else float(traffic_res.get("traffic", 0.5))
    events = int(overrides["events"]) if overrides.get("events") is not None else int(events_res.get("events", 0))

    if traffic >= 0.75:
        risks.append(f"High congestion ({int(traffic * 100)}%) — avenue bottlenecks expected.")
    if str(weather.get("condition", "")).lower() in ("rain", "snow", "storm"):
        risks.append(f"Inclement weather ({weather.get('condition')}) — demand surge and slower fleet speeds.")
    if events >= 5:
        risks.append(f"Elevated NYC events ({events} active) — venue egress spikes expected.")

    return {
        "weather_traffic_findings": {
            "weather": weather,
            "traffic": traffic,
            "traffic_pct": int(traffic * 100),
            "events": events,
            "weather_source": weather_res.get("source", "fallback"),
            "traffic_source": traffic_res.get("source", "fallback"),
        },
        "operational_risks": risks,
        "tools_executed": tools_log,
        "errors": errors,
        "agent_queue": _pop_queue(state, "weather_traffic_agent"),
    }


def demand_agent_node(state: OpsAgentState, mcp_client: OpsMCPClient) -> OpsAgentState:
    sid = state.get("session_id")
    overrides = state.get("context_overrides", {})
    wt = state.get("weather_traffic_findings", {})
    tools_log = list(state.get("tools_executed", []))
    errors = list(state.get("errors", []))

    weather_cond = overrides.get("weather") or wt.get("weather", {}).get("condition")
    traffic_val = overrides.get("traffic") if overrides.get("traffic") is not None else wt.get("traffic")
    events_val = overrides.get("events") if overrides.get("events") is not None else wt.get("events")
    hour_val = overrides.get("hour")

    city_args: Dict[str, Any] = {}
    if hour_val is not None:
        city_args["hour"] = int(hour_val)
    if traffic_val is not None:
        city_args["traffic"] = float(traffic_val)
    if weather_cond:
        city_args["weather"] = str(weather_cond)
    if events_val is not None:
        city_args["events"] = int(events_val)

    citywide_res = mcp_client.call_tool("get_citywide_demand", city_args, session_id=sid, agent_name="demand_agent")
    hotspots_res = mcp_client.call_tool("identify_demand_hotspots", {"top_n": 5, **city_args}, session_id=sid, agent_name="demand_agent")

    focus_id = _extract_focus_zone_id(state.get("query", ""), overrides)
    forecast_res = mcp_client.call_tool(
        "get_24h_forecast",
        {"location_id": focus_id, "weather": str(weather_cond or "Clear"), "events": int(events_val or 0)},
        session_id=sid,
        agent_name="demand_agent",
    )

    tools_log.extend(
        [
            {"agent": "demand_agent", "tool": "get_citywide_demand", "status": "error" if citywide_res.get("error") else "success"},
            {"agent": "demand_agent", "tool": "identify_demand_hotspots", "status": "error" if hotspots_res.get("error") else "success"},
            {"agent": "demand_agent", "tool": "get_24h_forecast", "status": "error" if forecast_res.get("error") else "success"},
        ]
    )
    for res in (citywide_res, hotspots_res, forecast_res):
        if res.get("error"):
            errors.append(res["error"])

    # Slice next 3 hours from 24h forecast
    curr_hour = int(hour_val) if hour_val is not None else int(citywide_res.get("hour", 12))
    next_hours = {(curr_hour + i) % 24 for i in range(3)}
    fc_points = [
        {"hour": p["hour"], "zone": forecast_res.get("zone", "Times Square"), "predicted_demand": p["predicted_demand"]}
        for p in forecast_res.get("forecast", [])
        if p["hour"] in next_hours
    ]

    return {
        "demand_findings": {
            "hour": curr_hour,
            "hotspots": hotspots_res.get("hotspots", []),
            "citywide_demand": citywide_res.get("top_5_demand_zones", []),
            "total_predicted_demand": citywide_res.get("total_predicted_demand", 0),
            "forecast_window": fc_points,
            "peak_hour": forecast_res.get("peak_hour"),
            "peak_demand": forecast_res.get("peak_demand"),
        },
        "tools_executed": tools_log,
        "errors": errors,
        "agent_queue": _pop_queue(state, "demand_agent"),
    }


def fleet_agent_node(state: OpsAgentState, mcp_client: OpsMCPClient) -> OpsAgentState:
    sid = state.get("session_id")
    overrides = state.get("context_overrides", {})
    wt = state.get("weather_traffic_findings", {})
    demand_f = state.get("demand_findings", {})
    tools_log = list(state.get("tools_executed", []))
    errors = list(state.get("errors", []))

    hour_val = int(overrides.get("hour") if overrides.get("hour") is not None else demand_f.get("hour", 18))
    traffic_val = float(overrides.get("traffic") if overrides.get("traffic") is not None else wt.get("traffic", 0.5))
    weather_cond = str(overrides.get("weather") or wt.get("weather", {}).get("condition", "Clear"))
    events_val = int(overrides.get("events") if overrides.get("events") is not None else wt.get("events", 0))

    status_res = mcp_client.call_tool(
        "get_fleet_status",
        {"hour": hour_val, "traffic": traffic_val, "weather": weather_cond, "events": events_val},
        session_id=sid,
        agent_name="fleet_agent",
    )
    rebalance_res = mcp_client.call_tool(
        "recommend_fleet_rebalance",
        {"hour": hour_val, "traffic": traffic_val, "weather": weather_cond, "events": events_val, "method": "scipy"},
        session_id=sid,
        agent_name="fleet_agent",
    )

    tools_log.extend(
        [
            {"agent": "fleet_agent", "tool": "get_fleet_status", "status": "error" if status_res.get("error") else "success"},
            {"agent": "fleet_agent", "tool": "recommend_fleet_rebalance", "status": "error" if rebalance_res.get("error") else "success"},
        ]
    )
    for res in (status_res, rebalance_res):
        if res.get("error"):
            errors.append(res["error"])

    return {
        "fleet_findings": {
            "fleet_status": {
                "summary": status_res.get("summary", {}),
                "supply_data_disclaimer": status_res.get("supply_data_disclaimer", "Simulated baseline driver estimates."),
            },
            "fleet_rebalance": rebalance_res,
        },
        "tools_executed": tools_log,
        "errors": errors,
        "agent_queue": _pop_queue(state, "fleet_agent"),
    }


def revenue_agent_node(state: OpsAgentState, mcp_client: OpsMCPClient) -> OpsAgentState:
    sid = state.get("session_id")
    overrides = state.get("context_overrides", {})
    wt = state.get("weather_traffic_findings", {})
    demand_f = state.get("demand_findings", {})
    tools_log = list(state.get("tools_executed", []))
    errors = list(state.get("errors", []))

    hour_val = overrides.get("hour") if overrides.get("hour") is not None else demand_f.get("hour")
    weather_cond = overrides.get("weather") or wt.get("weather", {}).get("condition")
    traffic_val = overrides.get("traffic") if overrides.get("traffic") is not None else wt.get("traffic")

    params: Dict[str, Any] = {}
    if hour_val is not None:
        params["hour"] = int(hour_val)
    if weather_cond:
        params["weather"] = str(weather_cond)
    if traffic_val is not None:
        params["traffic"] = float(traffic_val)

    surge_res = mcp_client.call_tool("calculate_surge", {k: v for k, v in params.items() if k in ("hour", "weather")}, session_id=sid, agent_name="revenue_agent")
    rev_res = mcp_client.call_tool("estimate_hourly_revenue", params, session_id=sid, agent_name="revenue_agent")

    tools_log.extend(
        [
            {"agent": "revenue_agent", "tool": "calculate_surge", "status": "error" if surge_res.get("error") else "success"},
            {"agent": "revenue_agent", "tool": "estimate_hourly_revenue", "status": "error" if rev_res.get("error") else "success"},
        ]
    )
    for res in (surge_res, rev_res):
        if res.get("error"):
            errors.append(res["error"])

    return {
        "revenue_findings": {
            "average_surge_multiplier": surge_res.get("average_surge_multiplier", rev_res.get("average_surge_multiplier", 1.0)),
            "total_estimated_hourly_revenue": rev_res.get("total_estimated_hourly_revenue", 0.0),
            "top_revenue_zones": rev_res.get("top_5_revenue_zones", []),
        },
        "tools_executed": tools_log,
        "errors": errors,
        "agent_queue": _pop_queue(state, "revenue_agent"),
    }


def knowledge_agent_node(state: OpsAgentState, mcp_client: OpsMCPClient) -> OpsAgentState:
    sid = state.get("session_id")
    wt = state.get("weather_traffic_findings", {})
    demand_f = state.get("demand_findings", {})
    overrides = state.get("context_overrides", {})
    tools_log = list(state.get("tools_executed", []))

    # Use Hybrid RAG locally (and also invoke MCP search_ops_knowledge for protocol traceability)
    retriever = get_hybrid_retriever()
    ctx = {
        "hour": overrides.get("hour", demand_f.get("hour", 18)),
        "weather": overrides.get("weather", wt.get("weather", {}).get("condition", "Clear")),
        "traffic": overrides.get("traffic", wt.get("traffic", 0.5)),
        "events": overrides.get("events", wt.get("events", 0)),
        "pickup": overrides.get("pickup_zone", ""),
        "top_zones": demand_f.get("hotspots", []),
    }
    static_docs, live_docs = retriever.retrieve(state.get("query", ""), context_data=ctx, top_k=4)

    mcp_rag = mcp_client.call_tool(
        "search_ops_knowledge",
        {"query": state.get("query", "")[:300], "top_k": 3},
        session_id=sid,
        agent_name="knowledge_agent",
    )
    tools_log.append(
        {"agent": "knowledge_agent", "tool": "search_ops_knowledge", "status": "error" if mcp_rag.get("error") else "success"}
    )

    all_sources = live_docs + static_docs
    return {
        "knowledge_findings": {"sources": all_sources},
        "rag_sources": all_sources,
        "tools_executed": tools_log,
        "agent_queue": _pop_queue(state, "knowledge_agent"),
    }
