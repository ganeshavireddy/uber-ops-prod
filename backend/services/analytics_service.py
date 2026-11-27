from typing import Any, Dict, List

from backend.services.demand_service import demand_service
from backend.services.fleet_optimizer import fleet_optimizer
from backend.services.telemetry_service import telemetry_service


class AnalyticsService:
    """Computes citywide revenue, surge, and operational incident analytics."""

    def get_citywide_analytics(
        self,
        hour: int,
        traffic: float,
        weather: str,
        events: int,
        day_of_week: int = -1,
    ) -> Dict[str, Any]:
        citywide = demand_service.get_citywide_predictions(
            hour=hour, traffic=traffic, weather=weather, events=events, day_of_week=day_of_week
        )
        fleet = fleet_optimizer.analyze_fleet_status(
            hour=hour, traffic=traffic, weather=weather, events=events, day_of_week=day_of_week
        )
        total_demand = sum(z["predicted_demand"] for z in citywide)
        total_revenue = round(sum(z["estimated_revenue"] for z in citywide), 2)
        avg_surge = round(sum(z["surge_multiplier"] for z in citywide) / max(1, len(citywide)), 2)

        return {
            "hour": hour,
            "weather": weather,
            "traffic": traffic,
            "events": events,
            "total_predicted_demand": total_demand,
            "total_estimated_hourly_revenue": total_revenue,
            "average_surge_multiplier": avg_surge,
            "top_5_revenue_zones": sorted(citywide, key=lambda z: z["estimated_revenue"], reverse=True)[:5],
            "top_5_demand_zones": citywide[:5],
            "fleet_summary": fleet["summary"],
        }

    def detect_active_incidents(
        self,
        hour: int,
        traffic: float,
        weather: str,
        events: int,
    ) -> List[Dict[str, Any]]:
        incidents: List[Dict[str, Any]] = []
        citywide = demand_service.get_citywide_predictions(
            hour=hour, traffic=traffic, weather=weather, events=events
        )

        if traffic >= 0.75:
            incidents.append(
                {
                    "zone_id": 230,
                    "zone_name": "Midtown / Times Square Corridor",
                    "severity": "high" if traffic >= 0.85 else "medium",
                    "category": "traffic",
                    "title": f"High Citywide Congestion ({int(traffic * 100)}%)",
                    "description": "Traffic congestion exceeds 75%. Expect avenue bottlenecks and elevated pickup ETAs.",
                    "recommendation": "Stage drivers on cross-streets and prioritize short-haul trips.",
                }
            )

        if str(weather).strip().lower() in {"rain", "snow", "storm"}:
            incidents.append(
                {
                    "zone_id": None,
                    "zone_name": "NYC Metro",
                    "severity": "high",
                    "category": "weather",
                    "title": f"Inclement Weather Alert: {weather}",
                    "description": f"{weather} conditions increase demand by ~25-45% and trigger 1.5x weather surge.",
                    "recommendation": "Broadcast driver safety alerts and stage XL/SUV units near Penn Station & Grand Central.",
                }
            )

        if events >= 5:
            incidents.append(
                {
                    "zone_id": 164,
                    "zone_name": "Midtown South / Venue Hubs",
                    "severity": "medium",
                    "category": "event",
                    "title": f"Active Major Events Spike ({events} events)",
                    "description": "Elevated event egress activity expected around MSG and major NYC venues.",
                    "recommendation": "Stage vehicles 2-3 blocks outside venue perimeter closures.",
                }
            )

        for z in citywide[:3]:
            if z["predicted_demand"] >= 180:
                incidents.append(
                    {
                        "zone_id": z["location_id"],
                        "zone_name": z["zone"],
                        "severity": "high" if z["predicted_demand"] >= 230 else "medium",
                        "category": "demand",
                        "title": f"High Demand Alert in {z['zone']} ({z['predicted_demand']} rides/hr)",
                        "description": f"Predicted hourly demand reached {z['predicted_demand']} rides/hr at {z['surge_multiplier']}x surge.",
                        "recommendation": f"Review fleet rebalancing recommendations targeting {z['zone']}.",
                    }
                )
        return incidents

    def get_live_snapshot(self) -> Dict[str, Any]:
        t = telemetry_service.get_live_telemetry()
        return self.get_citywide_analytics(
            hour=t["hour"],
            traffic=t["traffic"],
            weather=t["weather_condition"],
            events=t["events"],
            day_of_week=t["day_of_week"],
        )


analytics_service = AnalyticsService()
