import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai_engine.evaluation.evaluator import DeterministicMockMCPClient, run_evaluation_suite
from ai_engine.agents.graph import OpsAgentOrchestrator


def test_milestone_1_query_and_10_eval_scenarios():
    summary = run_evaluation_suite(persist=True)
    assert summary["total_scenarios"] == 10
    assert summary["task_completion_rate"] >= 0.9
    assert summary["avg_retrieval_recall"] >= 0.7

    # Explicit Milestone 1 verification
    orch = OpsAgentOrchestrator(mcp_client=DeterministicMockMCPClient())
    res = orch.run(
        query="Analyze NYC ride demand for the next three hours and recommend where to deploy drivers.",
        session_id="milestone-1-test",
    )
    assert "demand_agent" in res["selected_agents"]
    assert "fleet_agent" in res["selected_agents"]
    assert len(res["tools_executed"]) >= 4
    assert len(res["structured_report"]["high_demand_zones"]) > 0
    assert len(res["structured_report"]["fleet_recommendations"]) > 0
