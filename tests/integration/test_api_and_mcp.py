import asyncio
import os
import sys

from fastapi.testclient import TestClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.main import app


def test_fastapi_legacy_and_v1_endpoints():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["model_loaded"] is True
        assert client.get("/metrics").status_code == 200

        # Legacy contracts
        r_leg = client.post("/predict", json={"location_id": 230, "hour": 18, "traffic": 0.8, "weather": "Rain", "events": 2})
        assert r_leg.status_code == 200
        assert r_leg.json()["prediction"] >= 1

        r_batch = client.post("/predict/batch", json={"items": [{"location_id": 230, "hour": 18, "traffic": 0.8, "weather": "Clear", "events": 0}]})
        assert r_batch.status_code == 200
        assert len(r_batch.json()["predictions"]) == 1

        # v1 endpoints
        assert client.post("/api/v1/predictions/zone", json={"location_id": 132, "hour": 18, "traffic": 0.7, "weather": "Clear", "events": 1}).status_code == 200
        assert client.get("/api/v1/forecasts/24h?location_id=230").status_code == 200
        assert client.get("/api/v1/predictions/hotspots?top_n=5").status_code == 200
        assert client.get("/api/v1/fleet/status").status_code == 200
        reb = client.post("/api/v1/fleet/rebalance", json={"hour": 18, "traffic": 0.8, "weather": "Rain", "events": 2, "method": "scipy"})
        assert reb.status_code == 200
        assert reb.json()["requires_human_approval"] is True
        assert client.get("/api/v1/analytics/revenue").status_code == 200
        assert client.get("/api/v1/analytics/surge").status_code == 200
        assert client.get("/api/v1/analytics/citywide").status_code == 200
        assert client.get("/api/v1/rag/sources").status_code == 200
        rag_q = client.post("/api/v1/rag/query", json={"query": "JFK airport dispatch", "top_k": 3})
        assert rag_q.status_code == 200
        assert rag_q.json()["retrieved_count"] >= 1


def test_mcp_server_discovery_via_stdio():
    from ai_engine.mcp_client import OpsMCPClient

    client = OpsMCPClient(server_url="")
    tools = asyncio.run(client.list_tools_async())
    tool_names = {t["name"] for t in tools}
    for expected in [
        "predict_zone_demand",
        "get_citywide_demand",
        "get_24h_forecast",
        "identify_demand_hotspots",
        "get_live_weather",
        "get_live_traffic",
        "get_active_events",
        "get_fleet_status",
        "recommend_fleet_rebalance",
        "calculate_surge",
        "estimate_hourly_revenue",
        "search_ops_knowledge",
    ]:
        assert expected in tool_names
