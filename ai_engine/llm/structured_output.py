"""Pydantic structured output schema and deterministic grounding builder for Ops reports."""

from typing import Any, Dict, List
from pydantic import BaseModel, Field


class ZoneDemandItem(BaseModel):
    location_id: int
    zone: str
    predicted_demand: int
    surge_multiplier: float = 1.0


class ForecastSummaryItem(BaseModel):
    hour: int
    zone: str
    predicted_demand: int


class FleetRecommendationItem(BaseModel):
    from_zone: str
    to_zone: str
    drivers_to_move: int
    distance_km: float
    estimated_unmet_reduction: int
    requires_human_approval: bool = True
    explanation: str


class OpsStructuredReport(BaseModel):
    query: str
    summary: str
    high_demand_zones: List[ZoneDemandItem] = Field(default_factory=list)
    forecast: List[ForecastSummaryItem] = Field(default_factory=list)
    fleet_recommendations: List[FleetRecommendationItem] = Field(default_factory=list)
    operational_risks: List[str] = Field(default_factory=list)
    estimated_revenue_impact: float = 0.0
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


def build_grounded_report(
    query: str,
    summary: str,
    tool_outputs: Dict[str, Any],
    sources: List[Dict[str, Any]],
    confidence: float = 0.85,
) -> OpsStructuredReport:
    """Construct an OpsStructuredReport strictly from verified tool outputs."""
    hotspots_raw = tool_outputs.get("hotspots", []) or tool_outputs.get("citywide_demand", [])[:5]
    high_demand = [
        ZoneDemandItem(
            location_id=int(z["location_id"]),
            zone=str(z["zone"]),
            predicted_demand=int(z["predicted_demand"]),
            surge_multiplier=float(z.get("surge_multiplier", 1.0)),
        )
        for z in hotspots_raw[:5]
    ]

    forecast_raw = tool_outputs.get("forecast_window", [])
    forecast_items = [
        ForecastSummaryItem(
            hour=int(f["hour"]),
            zone=str(f.get("zone", "NYC")),
            predicted_demand=int(f["predicted_demand"]),
        )
        for f in forecast_raw
    ]

    rebalance = tool_outputs.get("fleet_rebalance", {})
    recs_raw = rebalance.get("recommendations", []) if isinstance(rebalance, dict) else []
    fleet_recs = [
        FleetRecommendationItem(
            from_zone=str(r["from_zone"]),
            to_zone=str(r["to_zone"]),
            drivers_to_move=int(r["drivers_to_move"]),
            distance_km=float(r["distance_km"]),
            estimated_unmet_reduction=int(r["estimated_unmet_reduction"]),
            requires_human_approval=True,
            explanation=str(r["explanation"]),
        )
        for r in recs_raw[:5]
    ]

    risks = list(tool_outputs.get("operational_risks", []))
    rev_impact = float(tool_outputs.get("estimated_revenue_impact", 0.0))

    return OpsStructuredReport(
        query=query,
        summary=summary,
        high_demand_zones=high_demand,
        forecast=forecast_items,
        fleet_recommendations=fleet_recs,
        operational_risks=risks,
        estimated_revenue_impact=round(rev_impact, 2),
        sources=sources,
        confidence=round(min(1.0, max(0.0, confidence)), 2),
    )
