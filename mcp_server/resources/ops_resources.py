"""MCP Resources and Prompt Templates for Uber Ops AI."""

import json
from mcp_server.backend_client import call_backend, get_redis_live_metrics


def register_resources_and_prompts(mcp) -> None:
    @mcp.resource("nyc://zones", description="All 36 NYC taxi zones with LocationID, name, and coordinates.")
    def resource_zones() -> str:
        from backend.services.zones import get_zone_list
        return json.dumps(get_zone_list(), indent=2)

    @mcp.resource("nyc://live-metrics", description="Current live NYC weather, traffic, and events from Redis/telemetry.")
    def resource_live_metrics() -> str:
        cached = get_redis_live_metrics()
        if cached:
            return json.dumps(cached, indent=2)
        return json.dumps(call_backend("GET", "/api/v1/analytics/citywide"), indent=2)

    @mcp.resource("nyc://demand-forecast", description="24-hour demand forecast for Times Square (#230) as reference.")
    def resource_demand_forecast() -> str:
        return json.dumps(call_backend("GET", "/api/v1/forecasts/24h", params={"location_id": 230}), indent=2)

    @mcp.resource("nyc://fleet-status", description="Current citywide simulated fleet availability and demand gaps.")
    def resource_fleet_status() -> str:
        return json.dumps(call_backend("GET", "/api/v1/fleet/status"), indent=2)

    @mcp.resource("nyc://operational-policies", description="Catalog of NYC operational SOPs and zone playbooks.")
    def resource_policies() -> str:
        return json.dumps(call_backend("GET", "/api/v1/rag/sources"), indent=2)

    # -------------------- MCP PROMPT TEMPLATES --------------------

    @mcp.prompt("daily_operations_report", description="Generate a structured daily NYC ride-hailing operations briefing.")
    def daily_operations_report(focus_borough: str = "Manhattan") -> str:
        return (
            f"Generate a daily NYC operations report focusing on {focus_borough}. "
            "Use get_citywide_demand, get_live_weather, get_live_traffic, get_fleet_status, "
            "estimate_hourly_revenue, and search_ops_knowledge to ground all figures."
        )

    @mcp.prompt("fleet_optimization", description="Recommend operator-approved driver rebalancing across NYC zones.")
    def fleet_optimization(target_zone: str = "Midtown Center") -> str:
        return (
            f"Analyze supply-demand gaps around {target_zone} using get_fleet_status and recommend_fleet_rebalance. "
            "Explain deadhead distance, traffic impact, and confirm human operator approval is required."
        )

    @mcp.prompt("surge_analysis", description="Explain active surge multipliers and revenue opportunities.")
    def surge_analysis(weather: str = "Rain") -> str:
        return (
            f"Use calculate_surge and compare_zone_revenue under {weather} conditions, citing sop-surge-pricing."
        )

    @mcp.prompt("incident_analysis", description="Assess weather, traffic, or event operational risks.")
    def incident_analysis(incident_type: str = "High Congestion") -> str:
        return (
            f"Assess {incident_type} impacts using get_live_traffic, get_live_weather, get_active_events, "
            "and get_safety_protocol."
        )
