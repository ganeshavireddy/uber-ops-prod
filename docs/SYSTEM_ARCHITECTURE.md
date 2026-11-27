# System Architecture — Uber Ops AI

**Uber Ops AI** is a modular, agentic AI-powered NYC Ride-Hailing Operations Command Center.

## Layered Architecture

1. **Presentation Layer (`frontend/`)**
   - Multi-tab Streamlit Command Center covering 7 views: Command Center, Demand Intelligence (PyDeck + KMeans + 24h Altair), Fleet Intelligence, Surge Intelligence, AI Operations Co-Pilot, Incident Center, and AI Evaluation Center.
2. **Modular API Gateway (`backend/`)**
   - Versioned FastAPI routes under `/api/v1/{predictions,forecasts,fleet,analytics,rag,agent}` plus `/health`, `/ready`, `/metrics`, and backward-compatible `/`, `/predict`, `/predict/batch`.
   - Security middleware: correlation request IDs (`X-Request-ID`), API key & JWT auth, RBAC, sliding-window rate limiting, and prompt-injection filtering.
3. **Agentic AI & Hybrid RAG (`ai_engine/`)**
   - **LLM Provider (`ai_engine/llm/`)**: Groq Llama 3.3 70B with retries, timeouts, token/cost tracking, structured Pydantic output (`OpsStructuredReport`), and grounded fallback.
   - **Hybrid RAG (`ai_engine/rag/`)**: Sentence Transformers (`all-MiniLM-L6-v2`) + FAISS + BM25 + Reciprocal Rank Fusion (RRF) + operational-state boosting + citation validation over 13 NYC SOP & zone documents.
   - **LangGraph Multi-Agent (`ai_engine/agents/`)**: Supervisor Agent conditionally routing across 5 Specialist Agents (`weather_traffic_agent`, `demand_agent`, `fleet_agent`, `revenue_agent`, `knowledge_agent`) with session-isolated memory.
   - **Evaluation Framework (`ai_engine/evaluation/`)**: 10 deterministic test scenarios measuring retrieval precision/recall, faithfulness, tool accuracy, latency, token usage, fallback rate, and session isolation.
4. **MCP Server (`mcp_server/`)**
   - Official FastMCP server exposing 16 typed tools, 5 `nyc://` resources, and 4 prompt templates over `stdio` or `streamable-http`, connected to FastAPI & Redis.
5. **Data & Persistence (`backend/database/`, `redis`, `data_worker/`)**
   - Redis caches live weather/traffic/events (`live_metrics`), citywide predictions, and rate limits.
   - PostgreSQL (via SQLAlchemy + Alembic, with SQLite fallback locally) persists agent conversations, operational incidents, fleet recommendations, tool execution logs, evaluation results, and user accounts.
