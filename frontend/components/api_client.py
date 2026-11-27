"""API & Redis client helpers for the Streamlit Command Center."""

import json
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import redis
import requests

_RAW_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8001").strip().rstrip("/")
if _RAW_BACKEND_URL and not _RAW_BACKEND_URL.startswith(("http://", "https://")):
    _RAW_BACKEND_URL = f"http://{_RAW_BACKEND_URL}"
BACKEND_URL = _RAW_BACKEND_URL
API_KEY = os.getenv("OPS_API_KEY", "uber-ops-dev-key")
REDIS_HOST = os.getenv("REDIS_HOST", "127.0.0.1")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))


class OpsAPIClient:
    def __init__(self) -> None:
        self._redis: Optional[redis.Redis] = None
        self._redis_retry_after: float = 0.0

    def _headers(self) -> Dict[str, str]:
        return {"X-API-Key": API_KEY}

    def get_live_metrics(self) -> Dict[str, Any]:
        import time

        defaults = {"events": 0, "weather": {"temp": 15, "condition": "Clear"}, "traffic": None}
        now = time.time()
        if self._redis is None and now < self._redis_retry_after:
            return defaults
        try:
            if self._redis is None:
                self._redis = redis.Redis(
                    host=REDIS_HOST,
                    port=REDIS_PORT,
                    db=0,
                    decode_responses=True,
                    socket_connect_timeout=0.3,
                    socket_timeout=0.5,
                )
            self._redis.ping()
            raw = self._redis.get("live_metrics")
            if raw:
                return json.loads(raw)
        except Exception:
            self._redis = None
            self._redis_retry_after = now + 30.0
        return defaults

    @staticmethod
    def simulate_demand(h: int, t: float, w: str = "Clear", e: int = 0) -> int:
        base_demand = int(np.random.randint(40, 60))
        if 7 <= h <= 10:
            base_demand += int(np.random.randint(80, 120))
        elif 17 <= h <= 20:
            base_demand += int(np.random.randint(100, 150))
        elif h < 5:
            base_demand -= 20
        if t > 0.8:
            base_demand += 40
        if str(w).lower() in ("rain", "snow", "storm"):
            base_demand = int(base_demand * 1.2)
        base_demand += int(e) * 2
        return max(10, base_demand)

    def predict_single(self, loc_id: int, h: int, t: float, w: str, e: int, dow: int = -1) -> Tuple[int, str]:
        try:
            r = requests.post(
                f"{BACKEND_URL}/predict",
                json={"location_id": int(loc_id), "hour": int(h), "traffic": float(t), "weather": str(w), "events": int(e), "day_of_week": int(dow)},
                headers=self._headers(),
                timeout=4.0,
            )
            if r.status_code == 200:
                return int(r.json()["prediction"]), "ML Backend"
        except Exception:
            pass
        return self.simulate_demand(h, t, w, e), "Simulation Fallback"

    def predict_batch(self, items: List[Dict[str, Any]]) -> Tuple[List[int], str]:
        try:
            r = requests.post(
                f"{BACKEND_URL}/predict/batch",
                json={"items": items},
                headers=self._headers(),
                timeout=6.0,
            )
            if r.status_code == 200:
                preds = r.json().get("predictions", [])
                if len(preds) == len(items):
                    return preds, "ML Backend"
        except Exception:
            pass
        return [self.simulate_demand(i["hour"], i["traffic"], i["weather"], i["events"]) for i in items], "Simulation Fallback"

    def get_json(self, path: str, params: Optional[Dict[str, Any]] = None, timeout: float = 8.0) -> Dict[str, Any]:
        try:
            r = requests.get(f"{BACKEND_URL}{path}", params=params, headers=self._headers(), timeout=timeout)
            if r.status_code == 200:
                return r.json()
            return {"error": f"HTTP {r.status_code}: {r.text}"}
        except Exception as exc:
            return {"error": str(exc)}

    def post_json(self, path: str, body: Dict[str, Any], timeout: float = 20.0) -> Dict[str, Any]:
        try:
            r = requests.post(f"{BACKEND_URL}{path}", json=body, headers=self._headers(), timeout=timeout)
            if r.status_code == 200:
                return r.json()
            return {"error": f"HTTP {r.status_code}: {r.text}"}
        except Exception as exc:
            return {"error": str(exc)}


api_client = OpsAPIClient()
