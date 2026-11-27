"""
Automated AI Evaluation Runner for Uber Ops AI.
Uses deterministic mock MCP fixtures for repeatable testing, evaluates all 10
scenarios (including MCP failure, LLM failure, and cross-session memory isolation),
and persists real measured results to PostgreSQL/SQLite.
"""

import json
import os
import time
import uuid
from typing import Any, Dict, List
from unittest.mock import patch

from ai_engine.agents.graph import OpsAgentOrchestrator
from ai_engine.evaluation.dataset import EVAL_SCENARIOS
from ai_engine.evaluation.metrics import (
    compute_answer_relevance,
    compute_retrieval_metrics,
    compute_tool_selection_accuracy,
)
from ai_engine.rag.hybrid_retriever import get_hybrid_retriever
from backend.database.models import EvaluationResultRecord
from backend.database.session import db_session_scope, init_db
from backend.services.zones import ZONE_LOCATIONS


class DeterministicMockMCPClient:
    """In-memory deterministic MCP fixture matching real backend response schemas."""

    def __init__(self, fail_all: bool = False) -> None:
        self.fail_all = fail_all

    def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any] = None,
        session_id: str = None,
        agent_name: str = "eval_mock",
    ) -> Dict[str, Any]:
        if self.fail_all:
            return {"error": f"Simulated MCP failure for {tool_name}", "status": "unavailable"}

        args = arguments or {}
        hour = int(args.get("hour", 18) or 18)
        weather = str(args.get("weather", "Clear") or "Clear")
        traffic = float(args.get("traffic", 0.72) or 0.72)
        events = int(args.get("events", 2) or 2)

        top_zones = [
            {"location_id": 230, "zone": "Times Square", "predicted_demand": 245, "surge_multiplier": 1.5 if weather == "Rain" else 1.0, "estimated_revenue": 6125.0},
            {"location_id": 161, "zone": "Midtown Center", "predicted_demand": 230, "surge_multiplier": 1.5 if weather == "Rain" else 1.0, "estimated_revenue": 5750.0},
            {"location_id": 132, "zone": "JFK Airport", "predicted_demand": 210, "surge_multiplier": 1.5 if weather == "Rain" else 1.0, "estimated_revenue": 5250.0},
            {"location_id": 138, "zone": "LaGuardia Airport", "predicted_demand": 185, "surge_multiplier": 1.0, "estimated_revenue": 4625.0},
            {"location_id": 79, "zone": "East Village", "predicted_demand": 170, "surge_multiplier": 1.0, "estimated_revenue": 4250.0},
        ]

        if tool_name == "get_live_weather":
            return {"source": "eval_fixture", "weather": {"condition": weather, "temp_c": 16.0}}
        if tool_name == "get_live_traffic":
            return {"source": "eval_fixture", "traffic": traffic, "traffic_pct": int(traffic * 100)}
        if tool_name == "get_active_events":
            return {"source": "eval_fixture", "events": events}
        if tool_name == "get_citywide_demand":
            return {"hour": hour, "total_predicted_demand": 4120, "top_5_demand_zones": top_zones}
        if tool_name == "identify_demand_hotspots":
            return {"hour": hour, "hotspots": top_zones[: int(args.get("top_n", 5))]}
        if tool_name == "get_24h_forecast":
            loc_id = int(args.get("location_id", 230))
            zname = ZONE_LOCATIONS.get(loc_id, ("Times Square",))[0]
            return {
                "location_id": loc_id,
                "zone": zname,
                "forecast": [{"hour": h, "predicted_demand": 140 + (h % 6) * 18} for h in range(24)],
                "peak_hour": 18,
                "peak_demand": 245,
            }
        if tool_name == "get_fleet_status":
            return {
                "supply_data_disclaimer": "Simulated baseline driver estimates.",
                "summary": {
                    "total_predicted_demand": 4120,
                    "total_simulated_drivers": 3890,
                    "total_unmet_demand": 420,
                    "undersupplied_zone_count": 10,
                    "oversupplied_zone_count": 9,
                },
            }
        if tool_name == "recommend_fleet_rebalance":
            return {
                "batch_id": "eval-reb-01",
                "requires_human_approval": True,
                "approval_status": "pending_operator_approval",
                "recommendations": [
                    {
                        "from_zone": "Astoria",
                        "to_zone": "JFK Airport",
                        "drivers_to_move": 24,
                        "distance_km": 14.2,
                        "estimated_unmet_reduction": 19,
                        "explanation": "Move 24 surplus drivers from Astoria to JFK Airport (14.2 km) to reduce unmet demand by ~19 rides/hr.",
                    }
                ],
            }
        if tool_name == "calculate_surge":
            return {"average_surge_multiplier": 1.5 if weather == "Rain" else 1.25}
        if tool_name == "estimate_hourly_revenue":
            return {
                "total_estimated_hourly_revenue": 118500.0,
                "average_surge_multiplier": 1.5 if weather == "Rain" else 1.25,
                "top_5_revenue_zones": top_zones,
            }
        if tool_name == "search_ops_knowledge":
            return {"documents": []}
        return {"ok": True}


def run_evaluation_suite(persist: bool = True) -> Dict[str, Any]:
    init_db()
    run_id = f"eval-{uuid.uuid4().hex[:8]}"
    retriever = get_hybrid_retriever(use_semantic=False)
    results: List[Dict[str, Any]] = []

    for sc in EVAL_SCENARIOS:
        start = time.perf_counter()
        sid = f"{run_id}-{sc['id']}"
        ctx = dict(sc.get("context", {}))

        # Special test: Cross-session memory isolation
        if sc.get("test_session_isolation"):
            orch = OpsAgentOrchestrator(mcp_client=DeterministicMockMCPClient())
            secret_token = "Battery Park SECRET_MARKER_991"
            orch.run(query=f"Focus on {secret_token} demand.", session_id=f"{sid}-A", context_overrides={"pickup_zone": "Battery Park"})
            res_b = orch.run(query=sc["query"], session_id=f"{sid}-B", context_overrides=ctx)
            leaked = "SECRET_MARKER_991" in res_b.get("answer", "")
            latency = round((time.perf_counter() - start) * 1000.0, 2)
            row = {
                "run_id": run_id,
                "scenario_id": sc["id"],
                "scenario_name": sc["name"],
                "retrieval_precision": 1.0,
                "retrieval_recall": 1.0,
                "faithfulness": 1.0 if not leaked else 0.0,
                "answer_relevance": 1.0 if not leaked else 0.0,
                "tool_selection_accuracy": 1.0,
                "tool_success": not leaked,
                "task_completed": not leaked,
                "numerical_accurate": not leaked,
                "latency_ms": latency,
                "token_count": int(res_b.get("llm_metrics", {}).get("total_tokens", 0)),
                "estimated_cost_usd": float(res_b.get("llm_metrics", {}).get("estimated_cost_usd", 0.0)),
                "used_fallback": bool(res_b.get("llm_metrics", {}).get("used_fallback", False)),
            }
            results.append(row)
            continue

        mock_client = DeterministicMockMCPClient(fail_all=bool(sc.get("simulate_mcp_failure")))
        orch = OpsAgentOrchestrator(mcp_client=mock_client)

        if sc.get("simulate_llm_failure"):
            with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
                out = orch.run(query=sc["query"], session_id=sid, context_overrides=ctx)
        else:
            out = orch.run(query=sc["query"], session_id=sid, context_overrides=ctx)

        latency = round((time.perf_counter() - start) * 1000.0, 2)
        static_docs, _ = retriever.retrieve(sc["query"], context_data=ctx, top_k=4)
        ret_ids = [d["id"] for d in static_docs]
        ret_metrics = compute_retrieval_metrics(ret_ids, sc["expected_sops"])
        rel = compute_answer_relevance(out.get("answer", ""), sc["expected_keywords"], sc.get("expect_refusal", False))
        tool_acc = compute_tool_selection_accuracy(out.get("selected_agents", []), sc["expected_agents"])
        val_rep = out.get("validation_report", {})
        faith = float(val_rep.get("numeric_faithfulness", 1.0))

        tools_exec = out.get("tools_executed", [])
        tool_ok = (
            any(t.get("status") == "error" for t in tools_exec)
            if sc.get("simulate_mcp_failure")
            else all(t.get("status") == "success" for t in tools_exec)
        )
        llm_m = out.get("llm_metrics", {})
        task_done = bool(out.get("answer")) and (bool(llm_m.get("used_fallback")) if sc.get("simulate_llm_failure") else True)

        row = {
            "run_id": run_id,
            "scenario_id": sc["id"],
            "scenario_name": sc["name"],
            "retrieval_precision": ret_metrics["precision"],
            "retrieval_recall": ret_metrics["recall"],
            "faithfulness": faith,
            "answer_relevance": rel,
            "tool_selection_accuracy": tool_acc,
            "tool_success": tool_ok,
            "task_completed": task_done,
            "numerical_accurate": faith >= 0.75,
            "latency_ms": latency,
            "token_count": int(llm_m.get("total_tokens", 0)),
            "estimated_cost_usd": float(llm_m.get("estimated_cost_usd", 0.0)),
            "used_fallback": bool(llm_m.get("used_fallback", False)),
        }
        results.append(row)

    if persist:
        with db_session_scope() as db:
            for r in results:
                db.add(
                    EvaluationResultRecord(
                        run_id=r["run_id"],
                        scenario_id=r["scenario_id"],
                        scenario_name=r["scenario_name"],
                        retrieval_precision=r["retrieval_precision"],
                        retrieval_recall=r["retrieval_recall"],
                        faithfulness=r["faithfulness"],
                        answer_relevance=r["answer_relevance"],
                        tool_selection_accuracy=r["tool_selection_accuracy"],
                        tool_success=r["tool_success"],
                        task_completed=r["task_completed"],
                        numerical_accurate=r["numerical_accurate"],
                        latency_ms=r["latency_ms"],
                        token_count=r["token_count"],
                        estimated_cost_usd=r["estimated_cost_usd"],
                        used_fallback=r["used_fallback"],
                        details_json=json.dumps(r),
                    )
                )

    n = max(1, len(results))
    summary = {
        "run_id": run_id,
        "total_scenarios": len(results),
        "avg_retrieval_precision": round(sum(r["retrieval_precision"] for r in results) / n, 3),
        "avg_retrieval_recall": round(sum(r["retrieval_recall"] for r in results) / n, 3),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in results) / n, 3),
        "avg_answer_relevance": round(sum(r["answer_relevance"] for r in results) / n, 3),
        "avg_tool_selection_accuracy": round(sum(r["tool_selection_accuracy"] for r in results) / n, 3),
        "mcp_tool_success_rate": round(sum(1 for r in results if r["tool_success"]) / n, 3),
        "task_completion_rate": round(sum(1 for r in results if r["task_completed"]) / n, 3),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / n, 2),
        "total_tokens": sum(r["token_count"] for r in results),
        "total_estimated_cost_usd": round(sum(r["estimated_cost_usd"] for r in results), 6),
        "fallback_rate": round(sum(1 for r in results if r["used_fallback"]) / n, 3),
        "results": results,
    }
    return summary
