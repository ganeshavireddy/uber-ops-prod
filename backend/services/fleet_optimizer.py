"""
Intelligent Fleet Optimization Service.

Clearly separates ML-predicted demand from simulated baseline driver availability
and generates explainable, operator-approval-gated redistribution plans using
either Greedy matching or SciPy Linear Programming (`scipy.optimize.linprog`).
"""

import math
import uuid
from typing import Any, Dict, List
import numpy as np
from scipy.optimize import linprog

from backend.services.demand_service import demand_service
from backend.services.zones import ZONE_LOCATIONS, haversine_km


def estimate_simulated_driver_supply(
    zone_id: int,
    predicted_demand: int,
    hour: int,
    traffic: float,
) -> int:
    """
    Deterministic simulated driver supply model.
    Explicitly marked as simulated (NOT live Uber fleet telemetry).
    Creates realistic supply-demand imbalances: core hubs/airports tend to
    run undersupplied during peaks/weather while outer/residential zones hold surplus.
    """
    high_demand_hubs = {132, 138, 161, 162, 163, 164, 230, 231, 79, 249}
    outer_feeder_zones = {1, 2, 3, 5, 6, 7, 8, 14, 15, 40, 41, 42, 61, 232}

    if zone_id in high_demand_hubs:
        ratio = 0.72 if (7 <= hour <= 10 or 16 <= hour <= 21) else 0.88
    elif zone_id in outer_feeder_zones:
        ratio = 1.32
    else:
        ratio = 1.05

    # Heavy traffic traps drivers slightly longer, lowering effective hourly availability
    traffic_penalty = max(0.75, 1.0 - 0.15 * traffic)
    return max(5, int(round(predicted_demand * ratio * traffic_penalty)))


class FleetOptimizer:
    """Optimizes NYC zone driver redistribution under distance, traffic, and availability constraints."""

    def analyze_fleet_status(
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
        zones_status = []
        total_demand = 0
        total_drivers = 0
        total_unmet = 0

        for z in citywide:
            zid = z["location_id"]
            demand = z["predicted_demand"]
            drivers = estimate_simulated_driver_supply(zid, demand, hour, traffic)
            gap = demand - drivers  # >0 means undersupplied
            ratio = round(demand / max(1, drivers), 2)
            utilization = round(min(100.0, (min(demand, drivers) / max(1, drivers)) * 100.0), 1)

            if gap >= 15 or ratio >= 1.25:
                status_label = "undersupplied"
            elif gap <= -12 or ratio <= 0.85:
                status_label = "oversupplied"
            else:
                status_label = "balanced"

            total_demand += demand
            total_drivers += drivers
            total_unmet += max(0, gap)

            zones_status.append(
                {
                    "location_id": zid,
                    "zone": z["zone"],
                    "lat": z["lat"],
                    "lon": z["lon"],
                    "predicted_demand": demand,
                    "simulated_available_drivers": drivers,
                    "supply_source": "simulated_baseline",
                    "demand_driver_ratio": ratio,
                    "net_gap": gap,
                    "unmet_demand": max(0, gap),
                    "utilization_pct": utilization,
                    "status": status_label,
                    "surge_multiplier": z["surge_multiplier"],
                }
            )

        undersupplied = [z for z in zones_status if z["status"] == "undersupplied"]
        oversupplied = [z for z in zones_status if z["status"] == "oversupplied"]

        return {
            "hour": hour,
            "weather": weather,
            "traffic": traffic,
            "events": events,
            "supply_data_disclaimer": (
                "Driver counts are simulated baseline estimates for operational planning, "
                "not live Uber driver GPS telemetry."
            ),
            "summary": {
                "total_predicted_demand": total_demand,
                "total_simulated_drivers": total_drivers,
                "total_unmet_demand": total_unmet,
                "undersupplied_zone_count": len(undersupplied),
                "oversupplied_zone_count": len(oversupplied),
                "avg_fleet_utilization_pct": round(
                    sum(z["utilization_pct"] for z in zones_status) / max(1, len(zones_status)), 1
                ),
            },
            "zones": zones_status,
        }

    def recommend_rebalancing(
        self,
        hour: int,
        traffic: float,
        weather: str,
        events: int,
        method: str = "scipy",
        max_distance_km: float = 18.0,
        day_of_week: int = -1,
    ) -> Dict[str, Any]:
        status = self.analyze_fleet_status(
            hour=hour, traffic=traffic, weather=weather, events=events, day_of_week=day_of_week
        )
        zones = status["zones"]

        donors = [
            {"zone": z, "surplus": max(0, z["simulated_available_drivers"] - z["predicted_demand"])}
            for z in zones
            if z["simulated_available_drivers"] - z["predicted_demand"] >= 5
        ]
        receivers = [
            {"zone": z, "deficit": max(0, z["predicted_demand"] - z["simulated_available_drivers"])}
            for z in zones
            if z["predicted_demand"] - z["simulated_available_drivers"] >= 5
        ]

        batch_id = f"reb-{uuid.uuid4().hex[:10]}"
        recommendations: List[Dict[str, Any]] = []

        if donors and receivers:
            if method == "scipy":
                recommendations = self._optimize_scipy(donors, receivers, traffic, max_distance_km)
            if not recommendations:
                recommendations = self._optimize_greedy(donors, receivers, traffic, max_distance_km)

        total_moved = sum(r["drivers_to_move"] for r in recommendations)
        total_unmet_before = status["summary"]["total_unmet_demand"]
        total_unmet_reduction = sum(r["estimated_unmet_reduction"] for r in recommendations)
        unmet_after = max(0, total_unmet_before - total_unmet_reduction)

        return {
            "batch_id": batch_id,
            "method_used": method,
            "requires_human_approval": True,
            "approval_status": "pending_operator_approval",
            "supply_data_disclaimer": status["supply_data_disclaimer"],
            "unmet_demand_before": total_unmet_before,
            "estimated_unmet_demand_after": unmet_after,
            "estimated_unmet_reduction": total_unmet_reduction,
            "total_drivers_recommended_to_move": total_moved,
            "recommendations": recommendations[:12],
            "fleet_summary": status["summary"],
        }

    def _optimize_greedy(
        self,
        donors: List[Dict[str, Any]],
        receivers: List[Dict[str, Any]],
        traffic: float,
        max_distance_km: float,
    ) -> List[Dict[str, Any]]:
        rem_surplus = {d["zone"]["location_id"]: d["surplus"] for d in donors}
        receivers_sorted = sorted(receivers, key=lambda r: r["deficit"], reverse=True)
        moves: List[Dict[str, Any]] = []

        for rec in receivers_sorted:
            to_z = rec["zone"]
            needed = rec["deficit"]
            candidate_donors = sorted(
                donors,
                key=lambda d: haversine_km(d["zone"]["location_id"], to_z["location_id"]),
            )
            for don in candidate_donors:
                if needed <= 0:
                    break
                from_z = don["zone"]
                avail = rem_surplus[from_z["location_id"]]
                if avail <= 0:
                    continue
                dist_km = haversine_km(from_z["location_id"], to_z["location_id"])
                if dist_km > max_distance_km:
                    continue
                move_cnt = min(avail, needed)
                if move_cnt < 3:
                    continue
                rem_surplus[from_z["location_id"]] -= move_cnt
                needed -= move_cnt
                moves.append(self._format_move(from_z, to_z, move_cnt, dist_km, traffic))
        return moves

    def _optimize_scipy(
        self,
        donors: List[Dict[str, Any]],
        receivers: List[Dict[str, Any]],
        traffic: float,
        max_distance_km: float,
    ) -> List[Dict[str, Any]]:
        """
        Solve minimum-cost flow LP maximizing unmet-demand fulfillment while minimizing
        traffic-weighted deadhead travel distance.
        """
        n_d = len(donors)
        n_r = len(receivers)
        pairs = []
        costs = []

        for i, d in enumerate(donors):
            for j, r in enumerate(receivers):
                dist_km = haversine_km(d["zone"]["location_id"], r["zone"]["location_id"])
                if dist_km <= max_distance_km:
                    pairs.append((i, j, dist_km))
                    # Reward moving each driver (-100) minus traffic-weighted deadhead km penalty
                    costs.append(-100.0 + dist_km * (1.0 + 1.5 * traffic))

        if not pairs:
            return []

        n_vars = len(pairs)
        a_ub = []
        b_ub = []

        # Donor supply constraints
        for i, d in enumerate(donors):
            row = [1.0 if p[0] == i else 0.0 for p in pairs]
            a_ub.append(row)
            b_ub.append(float(d["surplus"]))

        # Receiver deficit constraints
        for j, r in enumerate(receivers):
            row = [1.0 if p[1] == j else 0.0 for p in pairs]
            a_ub.append(row)
            b_ub.append(float(r["deficit"]))

        res = linprog(
            c=np.array(costs),
            A_ub=np.array(a_ub),
            b_ub=np.array(b_ub),
            bounds=(0, None),
            method="highs",
        )
        if not res.success:
            return []

        moves: List[Dict[str, Any]] = []
        for idx, val in enumerate(res.x):
            move_cnt = int(math.floor(val))
            if move_cnt >= 3:
                i, j, dist_km = pairs[idx]
                moves.append(
                    self._format_move(
                        donors[i]["zone"],
                        receivers[j]["zone"],
                        move_cnt,
                        dist_km,
                        traffic,
                    )
                )
        moves.sort(key=lambda m: m["drivers_to_move"], reverse=True)
        return moves

    @staticmethod
    def _format_move(
        from_z: Dict[str, Any],
        to_z: Dict[str, Any],
        move_cnt: int,
        dist_km: float,
        traffic: float,
    ) -> Dict[str, Any]:
        # Each relocated driver absorbs ~1 ride/hr adjusted for congestion travel time
        efficiency = max(0.55, 1.0 - 0.30 * traffic)
        unmet_red = max(1, int(round(move_cnt * efficiency)))
        eta_min = int(round((dist_km / max(10.0, 32.0 * (1.0 - 0.65 * traffic))) * 60))
        return {
            "from_zone_id": from_z["location_id"],
            "from_zone": from_z["zone"],
            "to_zone_id": to_z["location_id"],
            "to_zone": to_z["zone"],
            "drivers_to_move": move_cnt,
            "distance_km": dist_km,
            "estimated_travel_min": eta_min,
            "estimated_unmet_reduction": unmet_red,
            "target_demand_driver_ratio": to_z["demand_driver_ratio"],
            "requires_human_approval": True,
            "explanation": (
                f"Move {move_cnt} surplus drivers from {from_z['zone']} (ratio {from_z['demand_driver_ratio']}) "
                f"to undersupplied {to_z['zone']} (ratio {to_z['demand_driver_ratio']}, {dist_km} km, ~{eta_min} min ETA) "
                f"to reduce unmet demand by ~{unmet_red} rides/hr."
            ),
        }


fleet_optimizer = FleetOptimizer()
