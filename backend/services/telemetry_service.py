import datetime
import json
import time
from typing import Any, Dict, Optional
import pytz
import redis
import requests

from backend.core.config import get_settings
from backend.core.logging_config import logger


class TelemetryService:
    """Manages Redis connectivity with automatic recovery, circuit breaker, and live NYC telemetry."""

    def __init__(self) -> None:
        self._client: Optional[redis.Redis] = None
        self._memory_cache: Dict[str, Any] = {}
        self._redis_retry_after: float = 0.0
        self._weather_cache: Optional[Dict[str, Any]] = None
        self._weather_cache_until: float = 0.0

    def _get_redis(self) -> Optional[redis.Redis]:
        now = time.time()
        if self._client is None and now < self._redis_retry_after:
            return None

        settings = get_settings()
        if self._client is None:
            try:
                client = redis.Redis(
                    host=settings.redis_host,
                    port=settings.redis_port,
                    db=settings.redis_db,
                    decode_responses=True,
                    socket_connect_timeout=0.3,
                    socket_timeout=0.5,
                )
                client.ping()
                self._client = client
                self._redis_retry_after = 0.0
            except Exception:
                self._client = None
                self._redis_retry_after = now + 30.0
        else:
            try:
                self._client.ping()
            except Exception:
                self._client = None
                self._redis_retry_after = now + 30.0
        return self._client

    def is_redis_healthy(self) -> bool:
        return self._get_redis() is not None

    def get_json(self, key: str) -> Optional[Dict[str, Any]]:
        r = self._get_redis()
        if r is not None:
            try:
                raw = r.get(key)
                if raw:
                    return json.loads(raw)
            except Exception as exc:
                logger.warning(f"Redis read failed for {key}: {exc}")
        return self._memory_cache.get(key)

    def set_json(self, key: str, value: Dict[str, Any], ttl_seconds: int = 300) -> None:
        self._memory_cache[key] = value
        r = self._get_redis()
        if r is not None:
            try:
                r.setex(key, ttl_seconds, json.dumps(value))
            except Exception as exc:
                logger.warning(f"Redis write failed for {key}: {exc}")

    @staticmethod
    def _simulated_traffic_for_hour(hour: int) -> float:
        if 0 <= hour <= 5:
            return 0.12
        if 7 <= hour <= 10:
            return 0.82
        if 16 <= hour <= 20:
            return 0.90
        if 21 <= hour <= 23:
            return 0.45
        return 0.42

    def _fetch_open_meteo_fallback(self) -> Dict[str, Any]:
        now = time.time()
        if self._weather_cache is not None and now < self._weather_cache_until:
            return self._weather_cache
        try:
            url = "https://api.open-meteo.com/v1/forecast?latitude=40.7128&longitude=-74.0060&current_weather=true"
            resp = requests.get(url, timeout=1.5)
            if resp.status_code == 200:
                cw = resp.json().get("current_weather", {})
                temp_c = float(cw.get("temperature", 15.0))
                code = int(cw.get("weathercode", 0))
                if code == 0:
                    cond = "Clear"
                elif code <= 3:
                    cond = "Partly Cloudy"
                elif code <= 67:
                    cond = "Rain"
                elif code <= 77:
                    cond = "Snow"
                else:
                    cond = "Storm"
                self._weather_cache = {"temp_c": temp_c, "condition": cond, "source": "open_meteo_live"}
                self._weather_cache_until = now + 300.0
                return self._weather_cache
        except Exception:
            pass
        self._weather_cache = {"temp_c": 15.0, "condition": "Clear", "source": "simulated_weather_default"}
        self._weather_cache_until = now + 60.0
        return self._weather_cache

    def get_live_telemetry(self) -> Dict[str, Any]:
        nyc_now = datetime.datetime.now(pytz.timezone("America/New_York"))
        cached = self.get_json("live_metrics")
        if cached:
            weather = cached.get("weather", {})
            traf = cached.get("traffic")
            return {
                "nyc_time": nyc_now.isoformat(),
                "hour": nyc_now.hour,
                "day_of_week": nyc_now.weekday(),
                "weather_temp_c": float(weather.get("temp", 15.0)),
                "weather_condition": str(weather.get("condition", "Clear")),
                "traffic": float(traf) if isinstance(traf, (int, float)) and traf > 0 else self._simulated_traffic_for_hour(nyc_now.hour),
                "traffic_source": "redis_live" if isinstance(traf, (int, float)) and traf > 0 else "simulated_hour_curve",
                "events": int(cached.get("events", 0)),
                "source": "redis_live_metrics",
            }

        weather_fb = self._fetch_open_meteo_fallback()
        return {
            "nyc_time": nyc_now.isoformat(),
            "hour": nyc_now.hour,
            "day_of_week": nyc_now.weekday(),
            "weather_temp_c": weather_fb["temp_c"],
            "weather_condition": weather_fb["condition"],
            "traffic": self._simulated_traffic_for_hour(nyc_now.hour),
            "traffic_source": "simulated_hour_curve",
            "events": 0,
            "source": weather_fb["source"],
        }


telemetry_service = TelemetryService()
