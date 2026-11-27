import os
from functools import lru_cache
from pydantic import BaseModel


class Settings(BaseModel):
    app_name: str = "Uber Ops AI Backend"
    app_version: str = "2.0.0"
    environment: str = os.getenv("ENVIRONMENT", "local")
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./uber_ops.db")
    redis_host: str = os.getenv("REDIS_HOST", "127.0.0.1")
    redis_port: int = int(os.getenv("REDIS_PORT", "6379"))
    redis_db: int = int(os.getenv("REDIS_DB", "0"))
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    llm_provider: str = os.getenv("LLM_PROVIDER", "groq")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    api_key: str = os.getenv("OPS_API_KEY", "uber-ops-dev-key")
    jwt_secret: str = os.getenv("JWT_SECRET", "uber-ops-local-jwt-secret-change-in-prod")
    require_auth: bool = os.getenv("REQUIRE_AUTH", "false").lower() == "true"
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
    mcp_server_command: str = os.getenv("MCP_SERVER_COMMAND", "")
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
