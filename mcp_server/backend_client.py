"""Shared HTTP & Redis client for the MCP server (never duplicates ML prediction logic)."""

import json
import logging
import os
import time
from typing import Any, Dict, Optional
import httpx
import redis

logger = logging.getLogger("uber_ops.mcp")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

BACKEND_URL = os.getenv("OPS_BACKEND_URL", os.getenv("BACKEND_URL", "http://127.0.0.1:8001"))
API_KEY = os.getenv("OPS_API_KEY", "uber-ops-dev-key")
REDIS_HOST = os.getenv("REDIS_HOST", "127.0.0.1")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
_REDIS_RETRY_AFTER = 0.0


def get_redis_live_metrics() -> Optional[Dict[str, Any]]:
    global _REDIS_RETRY_AFTER
    now = time.time()
    if now < _REDIS_RETRY_AFTER:
        return None
    try:
        r = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=0,
            decode_responses=True,
            socket_connect_timeout=0.25,
            socket_timeout=0.3,
        )
        raw = r.get("live_metrics")
        if raw:
            return json.loads(raw)
    except Exception as exc:
        _REDIS_RETRY_AFTER = now + 30.0
        logger.debug(f"Redis unavailable in MCP client: {exc}")
    return None


def call_backend(
    method: str,
    path: str,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    url = f"{BACKEND_URL.rstrip('/')}{path}"
    headers = {"X-API-Key": API_KEY}
    start = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(method=method, url=url, params=params, json=json_body, headers=headers)
            resp.raise_for_status()
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.info(f"MCP->Backend {method} {path} status={resp.status_code} latency_ms={latency_ms}")
            return resp.json()
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.error(f"MCP->Backend {method} {path} failed latency_ms={latency_ms}: {exc}")
        return {"error": f"Backend service error on {path}: {str(exc)}", "status": "unavailable"}
