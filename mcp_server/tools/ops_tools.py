"""MCP Server tools for Demand, Weather/Traffic, Fleet, Financial, and RAG operations."""

from typing import Optional
from pydantic import BaseModel, Field

from mcp_server.backend_client import call_backend, get_redis_live_metrics, logger


def register_tools(mcp) -> None:
    # -------------------- DEMAND TOOLS --------------------

    @mcp.tool(description="Predict hourly ride demand, surge, and revenue for a specific NYC taxi zone ID or name.")
    def predict_zone_demand(
        location_id: int = Field(..., ge=1, le=300, description="NYC TLC LocationID (e.g. 230 for Times Square, 132 for JFK)"),
        hour: int = Field(..., ge=0, le=23, description="Hour of day in 24h format (0-23)"),
        traffic: float = Field(0.5, ge=0.0, le=1.0, description="Traffic congestion ratio 0.0 to 1.0"),
        weather: str = Field("Clear", min_length=1, max_length=64, description="Weather condition: Clear, Rain, Snow, Storm"),
        events: int = Field(0, ge=0, le=100, description="Number of active NYC events"),
    ) -> dict:
        logger.info(f"Tool predict_zone_demand(location_id={location_id}, hour={hour})")
        return call_backend(
            "POST",
            "/api/v1/predictions/zone",
            json_body={
                "location_id": location_id,
                "hour": hour,
                "traffic": traffic,
                "weather": weather,
                "events": events,
            },
        )

    @mcp.tool(description="Get predicted hourly ride demand across all 36 NYC taxi zones.")
    def get_citywide_demand(
        hour: Optional[int] = Field(None, ge=0, le=23, description="Optional hour override (0-23); defaults to live NYC hour"),
        traffic: Optional[float] = Field(None, ge=0.0, le=1.0, description="Optional traffic override (0.0-1.0)"),
        weather: Optional[str] = Field(None, description="Optional weather override"),
        events: Optional[int] = Field(None, ge=0, le=100, description="Optional event count override"),
    ) -> dict:
        logger.info(f"Tool get_citywide_demand(hour={hour})")
        params = {}
        if hour is not None:
            params["hour"] = hour
        if traffic is not None:
            params["traffic"] = traffic
        if weather is not None:
            params["weather"] = weather
        if events is not None:
            params["events"] = events
        return call_backend("GET", "/api/v1/analytics/citywide", params=params)

    @mcp.tool(description="Retrieve the 24-hour hourly demand forecast curve for an NYC taxi zone.")
    def get_24h_forecast(
        location_id: int = Field(230, ge=1, le=300, description="NYC LocationID"),
        weather: str = Field("Clear", description="Weather condition"),
        events: int = Field(0, ge=0, le=100, description="Active events count"),
    ) -> dict:
        logger.info(f"Tool get_24h_forecast(location_id={location_id})")
        return call_backend(
            "GET",
            "/api/v1/forecasts/24h",
            params={"location_id": location_id, "weather": weather, "events": events},
        )

    @mcp.tool(description="Identify top high-demand NYC hotspot zones for a given hour and operational conditions.")
    def identify_demand_hotspots(
        top_n: int = Field(5, ge=1, le=36, description="Number of top zones to return"),
        hour: Optional[int] = Field(None, ge=0, le=23),
        traffic: Optional[float] = Field(None, ge=0.0, le=1.0),
        weather: Optional[str] = Field(None),
        events: Optional[int] = Field(None, ge=0, le=100),
    ) -> dict:
        logger.info(f"Tool identify_demand_hotspots(top_n={top_n}, hour={hour})")
        params = {"top_n": top_n}
        if hour is not None:
            params["hour"] = hour
        if traffic is not None:
            params["traffic"] = traffic
        if weather is not None:
            params["weather"] = weather
        if events is not None:
            params["events"] = events
        return call_backend("GET", "/api/v1/predictions/hotspots", params=params)

    # -------------------- WEATHER & TRAFFIC TOOLS --------------------

    @mcp.tool(description="Fetch live NYC weather telemetry from Redis or Open-Meteo fallback via backend.")
    def get_live_weather() -> dict:
        logger.info("Tool get_live_weather()")
        redis_data = get_redis_live_metrics()
        if redis_data and "weather" in redis_data:
            return {"source": "redis_live_metrics", "weather": redis_data["weather"]}
        snap = call_backend("GET", "/api/v1/analytics/citywide")
        return {
            "source": snap.get("telemetry_source", "backend_telemetry"),
            "weather": {
                "condition": snap.get("weather", "Clear"),
                "temp_c": snap.get("weather_temp_c", 15.0),
            },
        }

    @mcp.tool(description="Fetch current NYC traffic congestion ratio (0.0-1.0) from Redis or backend telemetry.")
    def get_live_traffic() -> dict:
        logger.info("Tool get_live_traffic()")
        redis_data = get_redis_live_metrics()
        if redis_data and isinstance(redis_data.get("traffic"), (int, float)) and redis_data["traffic"] > 0:
            return {"source": "redis_live_metrics", "traffic": redis_data["traffic"], "traffic_pct": int(redis_data["traffic"] * 100)}
        snap = call_backend("GET", "/api/v1/analytics/citywide")
        traf = float(snap.get("traffic", 0.5))
        return {"source": snap.get("traffic_source", "backend_telemetry"), "traffic": traf, "traffic_pct": int(traf * 100)}

    @mcp.tool(description="Get active NYC events count from Redis Ticketmaster cache or backend telemetry.")
    def get_active_events() -> dict:
        logger.info("Tool get_active_events()")
        redis_data = get_redis_live_metrics()
        if redis_data and "events" in redis_data:
            return {"source": "redis_live_metrics", "events": int(redis_data["events"])}
        snap = call_backend("GET", "/api/v1/analytics/citywide")
        return {"source": "backend_telemetry", "events": int(snap.get("events", 0))}

    # -------------------- FLEET TOOLS --------------------

    @mcp.tool(description="Get simulated driver availability, demand-to-driver ratios, and supply-demand gaps across NYC zones.")
    def get_fleet_status(
        hour: Optional[int] = Field(None, ge=0, le=23),
        traffic: Optional[float] = Field(None, ge=0.0, le=1.0),
        weather: Optional[str] = Field(None),
        events: Optional[int] = Field(None, ge=0, le=100),
    ) -> dict:
        logger.info(f"Tool get_fleet_status(hour={hour})")
        params = {}
        if hour is not None:
            params["hour"] = hour
        if traffic is not None:
            params["traffic"] = traffic
        if weather is not None:
            params["weather"] = weather
        if events is not None:
            params["events"] = events
        return call_backend("GET", "/api/v1/fleet/status", params=params)

    @mcp.tool(description="Compute optimal driver redistribution recommendations (requires human approval).")
    def recommend_fleet_rebalance(
        hour: int = Field(18, ge=0, le=23),
        traffic: float = Field(0.5, ge=0.0, le=1.0),
        weather: str = Field("Clear"),
        events: int = Field(0, ge=0, le=100),
        method: str = Field("scipy", pattern="^(greedy|scipy)$"),
    ) -> dict:
        logger.info(f"Tool recommend_fleet_rebalance(hour={hour}, method={method})")
        return call_backend(
            "POST",
            "/api/v1/fleet/rebalance",
            json_body={
                "hour": hour,
                "traffic": traffic,
                "weather": weather,
                "events": events,
                "method": method,
            },
        )

    @mcp.tool(description="Analyze supply-demand ratio and unmet demand for a specific NYC zone.")
    def analyze_zone_supply_demand(
        location_id: int = Field(..., ge=1, le=300),
        hour: Optional[int] = Field(None, ge=0, le=23),
    ) -> dict:
        logger.info(f"Tool analyze_zone_supply_demand(location_id={location_id})")
        params = {"hour": hour} if hour is not None else {}
        fleet = call_backend("GET", "/api/v1/fleet/status", params=params)
        for z in fleet.get("zones", []):
            if z.get("location_id") == location_id:
                return {
                    "zone_analysis": z,
                    "supply_data_disclaimer": fleet.get("supply_data_disclaimer", "Simulated baseline drivers"),
                }
        return {"error": f"Zone {location_id} not found in fleet status", "fleet_error": fleet.get("error")}

    # -------------------- FINANCIAL TOOLS --------------------

    @mcp.tool(description="Retrieve citywide and zone-level surge pricing multipliers.")
    def calculate_surge(
        hour: Optional[int] = Field(None, ge=0, le=23),
        weather: Optional[str] = Field(None),
    ) -> dict:
        logger.info(f"Tool calculate_surge(hour={hour}, weather={weather})")
        params = {}
        if hour is not None:
            params["hour"] = hour
        if weather is not None:
            params["weather"] = weather
        return call_backend("GET", "/api/v1/analytics/surge", params=params)

    @mcp.tool(description="Estimate citywide and top-zone hourly revenue under current or specified conditions.")
    def estimate_hourly_revenue(
        hour: Optional[int] = Field(None, ge=0, le=23),
        weather: Optional[str] = Field(None),
        traffic: Optional[float] = Field(None, ge=0.0, le=1.0),
    ) -> dict:
        logger.info(f"Tool estimate_hourly_revenue(hour={hour})")
        params = {}
        if hour is not None:
            params["hour"] = hour
        if weather is not None:
            params["weather"] = weather
        if traffic is not None:
            params["traffic"] = traffic
        return call_backend("GET", "/api/v1/analytics/revenue", params=params)

    @mcp.tool(description="Compare estimated hourly revenue across the top NYC zones.")
    def compare_zone_revenue(
        top_n: int = Field(10, ge=1, le=36),
        hour: Optional[int] = Field(None, ge=0, le=23),
    ) -> dict:
        logger.info(f"Tool compare_zone_revenue(top_n={top_n})")
        params = {"top_n": top_n}
        if hour is not None:
            params["hour"] = hour
        return call_backend("GET", "/api/v1/analytics/revenue", params=params)

    # -------------------- RAG TOOLS --------------------

    @mcp.tool(description="Search NYC operational SOPs, policies, and zone playbooks using Hybrid RAG.")
    def search_ops_knowledge(
        query: str = Field(..., min_length=2, max_length=500),
        top_k: int = Field(4, ge=1, le=10),
        category: Optional[str] = Field(None),
    ) -> dict:
        logger.info(f"Tool search_ops_knowledge(query={query[:60]})")
        return call_backend(
            "POST",
            "/api/v1/rag/query",
            json_body={"query": query, "top_k": top_k, "category": category},
        )

    @mcp.tool(description="Retrieve zone-specific operational playbook guidance for an NYC zone name.")
    def retrieve_zone_playbook(
        zone_name: str = Field(..., min_length=2, max_length=100),
    ) -> dict:
        logger.info(f"Tool retrieve_zone_playbook(zone_name={zone_name})")
        return call_backend(
            "POST",
            "/api/v1/rag/query",
            json_body={"query": f"{zone_name} playbook staging demand", "top_k": 3, "category": "Zone Playbook"},
        )

    @mcp.tool(description="Retrieve safety and emergency protocols for weather, congestion, or incidents.")
    def get_safety_protocol(
        condition: str = Field(..., min_length=2, max_length=100, description="e.g. Rain, Snow, Congestion, Emergency"),
    ) -> dict:
        logger.info(f"Tool get_safety_protocol(condition={condition})")
        return call_backend(
            "POST",
            "/api/v1/rag/query",
            json_body={"query": f"{condition} safety protocol alerts", "top_k": 3},
        )
