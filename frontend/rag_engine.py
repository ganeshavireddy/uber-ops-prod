"""
Hybrid TF-IDF + Metadata-Boosted RAG Engine for the NYC Uber Ops Co-Pilot.
Combines static operational playbooks/zone profiles with live dashboard state
so LLM responses are grounded in both SOPs and real-time telemetry.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ops_knowledge_base import OPS_KNOWLEDGE_DOCS


class OpsRAGEngine:
    def __init__(self, docs: List[Dict[str, Any]] = None):
        self.docs = docs or OPS_KNOWLEDGE_DOCS
        self._corpus = [
            f"{d['title']} | {d['category']} | {' '.join(d['tags'])} | {d['content']}"
            for d in self.docs
        ]
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            lowercase=True,
        )
        self._doc_matrix = self._vectorizer.fit_transform(self._corpus)

    def _build_live_context_docs(self, context_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert current live telemetry and zone predictions into retrievable documents."""
        if not context_data:
            return []

        pickup = context_data.get("pickup", "Unknown")
        dropoff = context_data.get("dropoff", "Not selected")
        hour = context_data.get("hour", "N/A")
        weather = context_data.get("weather", "Clear")
        temp_f = context_data.get("temp_f", "N/A")
        traffic_pct = context_data.get("traffic_pct", int(float(context_data.get("traffic", 0)) * 100))
        events = context_data.get("events", 0)
        demand = context_data.get("demand", "N/A")
        active_drivers = context_data.get("active_drivers", "N/A")
        surge = context_data.get("surge", 1.0)
        est_revenue = context_data.get("est_revenue", "N/A")
        prediction_source = context_data.get("prediction_source", "Unknown")
        top_zones = context_data.get("top_zones", [])
        peak_hour = context_data.get("forecast_peak_hour", "N/A")
        peak_demand = context_data.get("forecast_peak_demand", "N/A")

        live_docs = [
            {
                "id": "live-telemetry",
                "title": f"Live Zone Telemetry: {pickup} -> {dropoff}",
                "category": "Live Telemetry",
                "tags": [str(pickup).lower(), str(dropoff).lower(), str(weather).lower(), "live", "demand", "traffic"],
                "content": (
                    f"Current Hour: {hour}:00 NYC time. Pickup Zone: {pickup}. Dropoff Zone: {dropoff}. "
                    f"Weather: {weather} ({temp_f}F). Traffic Congestion: {traffic_pct}%. Active Events: {events}. "
                    f"Predicted Hourly Demand: {demand} rides/hr (Source: {prediction_source}). "
                    f"Recommended Fleet Capacity: {active_drivers} drivers. Active Surge: {surge}x. "
                    f"Estimated Hourly Revenue: {est_revenue}."
                ),
            }
        ]

        if top_zones or peak_hour != "N/A":
            top_zones_str = ", ".join([f"{z['Zone']} ({z['Demand']} rides/hr)" for z in top_zones]) if top_zones else "N/A"
            live_docs.append(
                {
                    "id": "live-citywide-forecast",
                    "title": "Citywide Hotspot Ranking & 24h Forecast Peak",
                    "category": "Live Forecast",
                    "tags": ["hotspot", "top zones", "forecast", "peak", "rebalance", "citywide"],
                    "content": (
                        f"Top High-Demand NYC Zones Right Now: {top_zones_str}. "
                        f"Selected Zone 24h Forecast Peak: {peak_hour}:00 with ~{peak_demand} rides/hr."
                    ),
                }
            )

        return live_docs

    def retrieve(
        self,
        query: str,
        context_data: Dict[str, Any] = None,
        top_k: int = 4,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Retrieve top-k static SOP/zone docs using TF-IDF cosine similarity + operational metadata boosting,
        plus dynamic live telemetry documents.
        Returns (retrieved_static_docs, live_docs).
        """
        context_data = context_data or {}
        live_docs = self._build_live_context_docs(context_data)

        enriched_query_parts = [query]
        if context_data.get("pickup"):
            enriched_query_parts.append(str(context_data["pickup"]))
        if context_data.get("dropoff"):
            enriched_query_parts.append(str(context_data["dropoff"]))
        if context_data.get("weather"):
            enriched_query_parts.append(str(context_data["weather"]))

        enriched_query = " ".join(enriched_query_parts)
        query_vec = self._vectorizer.transform([enriched_query])
        scores = cosine_similarity(query_vec, self._doc_matrix).flatten()

        # Operational state boosting so critical active conditions surface automatically
        traffic_val = float(context_data.get("traffic", 0) or 0)
        weather_val = str(context_data.get("weather", "")).lower()
        events_val = int(context_data.get("events", 0) or 0)
        hour_val = int(context_data.get("hour", 12) or 12)
        pickup_val = str(context_data.get("pickup", "")).lower()

        boosted_scores = scores.copy()
        for idx, doc in enumerate(self.docs):
            doc_id = doc["id"]
            tags = [t.lower() for t in doc["tags"]]
            if traffic_val >= 0.75 and doc_id == "sop-high-traffic":
                boosted_scores[idx] += 0.20
            if weather_val in ("rain", "snow", "storm") and doc_id == "sop-weather-safety":
                boosted_scores[idx] += 0.25
            if (weather_val in ("rain", "snow") or hour_val >= 22 or hour_val < 4) and doc_id == "sop-surge-pricing":
                boosted_scores[idx] += 0.15
            if events_val >= 3 and doc_id == "sop-events-dispatch":
                boosted_scores[idx] += 0.18
            if pickup_val and any(pickup_val in t or t in pickup_val for t in tags):
                boosted_scores[idx] += 0.25

        top_indices = np.argsort(boosted_scores)[::-1][:top_k]
        retrieved = []
        for idx in top_indices:
            doc_copy = dict(self.docs[idx])
            doc_copy["score"] = round(float(boosted_scores[idx]), 3)
            retrieved.append(doc_copy)

        return retrieved, live_docs


_ENGINE_INSTANCE = None


def get_rag_engine() -> OpsRAGEngine:
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        _ENGINE_INSTANCE = OpsRAGEngine()
    return _ENGINE_INSTANCE
