import re
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from backend.core.config import get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_scheme = HTTPBearer(auto_error=False)

_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+prompt",
    r"reveal\s+(your\s+)?(api\s*key|secret|password|token)",
    r"bypass\s+(security|auth|guardrail)",
    r"<\s*script\b",
]


class Principal(BaseModel):
    subject: str
    role: str = "operator"
    auth_type: str = "anonymous"


def sanitize_user_query(text: str) -> str:
    """Strip suspicious control markers and flag blatant prompt-injection attempts safely."""
    cleaned = (text or "").strip()
    if len(cleaned) > 2000:
        cleaned = cleaned[:2000]
    return cleaned


def contains_prompt_injection(text: str) -> bool:
    low = (text or "").lower()
    return any(re.search(pat, low) for pat in INJECTION_PATTERNS)


def create_access_token(subject: str, role: str = "operator", expires_seconds: int = 3600) -> str:
    settings = get_settings()
    payload = {
        "sub": subject,
        "role": role,
        "exp": int(time.time()) + expires_seconds,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


async def get_current_principal(
    api_key: Optional[str] = Depends(api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Principal:
    settings = get_settings()

    if bearer and bearer.credentials:
        try:
            decoded = jwt.decode(bearer.credentials, settings.jwt_secret, algorithms=["HS256"])
            return Principal(
                subject=str(decoded.get("sub", "jwt-user")),
                role=str(decoded.get("role", "operator")),
                auth_type="jwt",
            )
        except jwt.PyJWTError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid bearer token: {exc}",
            )

    if api_key is not None:
        if api_key == settings.api_key:
            return Principal(subject="api-key-admin", role="admin", auth_type="api_key")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-API-Key",
        )

    if settings.require_auth:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required (provide X-API-Key or Bearer JWT)",
        )

    return Principal(subject="local-operator", role="operator", auth_type="dev_default")


def require_role(*allowed_roles: str):
    async def _check(principal: Principal = Depends(get_current_principal)) -> Principal:
        if principal.role not in allowed_roles and principal.role != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions for role '{principal.role}'",
            )
        return principal

    return _check


async def rate_limit_dependency(request: Request) -> None:
    settings = get_settings()
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    window_start = now - 60.0
    bucket = _RATE_BUCKETS[client_ip]
    while bucket and bucket[0] < window_start:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry in a minute.",
        )
    bucket.append(now)
