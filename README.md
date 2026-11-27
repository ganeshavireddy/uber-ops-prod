# Uber Ops AI — Agentic Intelligence & Fleet Optimization Platform

An agentic AI-powered **NYC Ride-Hailing Operations Command Center** built on top of `uber-ops-prod`. It combines **scikit-learn ML demand forecasting**, **Groq Llama 3.3 70B reasoning**, **Hybrid FAISS + BM25 + RRF RAG**, a dedicated **`mcp 2.x` (`MCPServer`) server**, a **LangGraph multi-agent supervisor**, **SciPy/Greedy fleet optimization**, **Redis live telemetry**, **PostgreSQL/SQLAlchemy persistence**, and an **automated 10-scenario AI Evaluation Center**.

---

## Architecture Overview

See [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) and [docs/ARCHITECTURE_AUDIT.md](docs/ARCHITECTURE_AUDIT.md) for full technical details.

```text
+-------------------------------------------------------------------------+
|                   Streamlit Command Center (7 Views)                    |
|  Command | Demand | Fleet | Surge | AI Co-Pilot | Incidents | AI Eval   |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                    FastAPI Modular Gateway (/api/v1/*)                  |
|  Predictions | Fleet Optimizer | Analytics | Hybrid RAG | LangGraph API |
+------------------+----------------------------------+-------------------+
                   |                                  |
                   v                                  v
+-----------------------------------+  +----------------------------------+
|   LangGraph Multi-Agent Engine    |  |   MCPServer (mcp 2.x, 16 Tools)  |
|  Supervisor -> 5 Specialist Agents|<>|  5 nyc:// Resources | 4 Prompts  |
+-----------------------------------+  +----------------------------------+
                   |                                  |
                   v                                  v
+-----------------------------------+  +----------------------------------+
|  PostgreSQL / SQLite (SQLAlchemy) |  |  Redis Cache + Data Worker       |
|  Conversations, Fleet, Evals, Logs|  |  Open-Meteo, TomTom, Ticketmaster|
+-----------------------------------+  +----------------------------------+
```

---

## Project Structure

```text
uber-ops-prod/
├── ai_engine/
│   ├── llm/          # Groq LLMProvider, prompt-injection guards, OpsStructuredReport
│   ├── rag/          # Hybrid FAISS + BM25 + RRF retriever, 13 SOPs, citation validator
│   ├── agents/       # LangGraph Supervisor + 5 Specialist Agents + session memory
│   ├── evaluation/   # 10 deterministic eval scenarios, metrics & runner
│   └── mcp_client.py # MCP ClientSession (stdio & streamable-http) + DB tool logging
├── backend/
│   ├── main.py       # FastAPI entrypoint, correlation IDs, legacy + /api/v1/* routers
│   ├── core/         # Settings, JSON correlation logger, API key/JWT auth, rate limiter
│   ├── database/     # SQLAlchemy models, session (Postgres/SQLite WAL), Alembic migrations
│   ├── routes/       # predictions, fleet, analytics, rag, agent, monitoring routers
│   ├── schemas/      # Pydantic v2 request/response contracts
│   ├── services/     # demand_service, fleet_optimizer, telemetry_service, analytics_service, zones
│   └── src/          # ML training pipeline (train_enhanced_model.py) & offline helpers
├── mcp_server/
│   ├── server.py     # Dedicated MCPServer (stdio / streamable-http on port 8090)
│   ├── tools/        # 16 typed Demand, Weather/Traffic, Fleet, Financial & RAG tools
│   └── resources/    # 5 nyc:// resources & 4 MCP prompt templates
├── frontend/
│   ├── streamlit_app.py            # 7-tab Command Center + sidebar controls & quick chat
│   ├── components/api_client.py    # Backend/Redis client with circuit breaker & fallback
│   ├── components/dashboard_views.py # All 7 dashboard section renderers
│   ├── chat_interface.py           # Sidebar RAG Co-Pilot orchestration
│   ├── rag_engine.py               # Hybrid RAG wrapper (ai_engine + TF-IDF fallback)
│   └── ops_knowledge_base.py       # Base 10 NYC operational playbooks
├── data_worker/
│   └── worker.py     # 15-min background Open-Meteo, TomTom & Ticketmaster poller -> Redis
├── tests/
│   ├── unit/         # Core, zones, fleet optimizer, security, RAG & LLM tests
│   ├── integration/  # FastAPI endpoints & MCP stdio tool discovery tests
│   └── evaluation/   # Milestone 1 & 10-scenario AI evaluation tests
├── docs/
│   ├── ARCHITECTURE_AUDIT.md
│   └── SYSTEM_ARCHITECTURE.md
├── docker-compose.yml
├── render.yaml
└── .env.example
```

---

## Key Capabilities

- **36 NYC Taxi Zone Demand Forecasting**: `RandomForestRegressor` predicting single-zone, batch, 24-hour curves, and citywide hotspots (`/api/v1/predictions/*`, `/api/v1/forecasts/24h`, plus backward-compatible `/predict` and `/predict/batch`).
- **Intelligent Fleet Optimizer (`backend/services/fleet_optimizer.py`)**: Computes demand-to-driver ratios, separates ML demand from explicitly labeled simulated driver availability, recommends rebalancing via **SciPy LP (`linprog`)** or **Greedy** allocation, and enforces `requires_human_approval = True`.
- **Hybrid RAG (`ai_engine/rag/`)**: Combines Sentence Transformers (`all-MiniLM-L6-v2`) + FAISS + BM25 (`rank_bm25`) + Reciprocal Rank Fusion (RRF) + operational-state boosting + citation/numerical validation across 13 NYC operational playbooks (with automatic `BM25 + TF-IDF + RRF` fallback when `ENABLE_SEMANTIC_RAG=false` or offline).
- **Dedicated MCP Server (`mcp_server/`)**: Official `mcp 2.x` `MCPServer` exposing 16 typed tools, 5 `nyc://` resources, and 4 prompt templates over `stdio` or `streamable-http`.
- **LangGraph Multi-Agent Supervisor (`ai_engine/agents/`)**: Conditionally routes queries across Weather/Traffic, Demand Intelligence, Fleet Optimization, Revenue Intelligence, and Operations Knowledge agents with `session_id`-isolated conversation memory.
- **AI Evaluation Center (`ai_engine/evaluation/`)**: 10 deterministic test scenarios measuring retrieval precision/recall, numeric faithfulness, answer relevance, MCP tool accuracy, latency, token usage, cost, fallback rate, and cross-session memory isolation.

---

## API & MCP Reference

### FastAPI Endpoints
| Group | Endpoints |
| :--- | :--- |
| **Predictions & Forecasts** | `POST /api/v1/predictions/zone`, `POST /api/v1/predictions/batch`, `GET /api/v1/forecasts/24h`, `GET /api/v1/predictions/hotspots` *(plus legacy `GET /`, `POST /predict`, `POST /predict/batch`)* |
| **AI Agent (LangGraph)** | `POST /api/v1/agent/chat`, `POST /api/v1/agent/analyze`, `GET /api/v1/agent/history`, `POST /api/v1/agent/execute`, `GET /api/v1/agent/tool-logs` |
| **Fleet Management** | `GET /api/v1/fleet/status`, `POST /api/v1/fleet/rebalance`, `GET /api/v1/fleet/recommendations` |
| **Analytics & Eval** | `GET /api/v1/analytics/revenue`, `GET /api/v1/analytics/surge`, `GET /api/v1/analytics/citywide`, `GET /api/v1/analytics/incidents`, `GET /api/v1/analytics/evaluation`, `POST /api/v1/analytics/evaluation/run` |
| **Hybrid RAG** | `POST /api/v1/rag/query`, `POST /api/v1/rag/ingest`, `GET /api/v1/rag/sources` |
| **Monitoring** | `GET /health`, `GET /ready`, `GET /metrics` |

### MCP Server Capabilities (`mcp_server/`)
- **Tools (16):** `predict_zone_demand`, `get_citywide_demand`, `get_24h_forecast`, `identify_demand_hotspots`, `get_live_weather`, `get_live_traffic`, `get_active_events`, `get_fleet_status`, `recommend_fleet_rebalance`, `analyze_zone_supply_demand`, `calculate_surge`, `estimate_hourly_revenue`, `compare_zone_revenue`, `search_ops_knowledge`, `retrieve_zone_playbook`, `get_safety_protocol`
- **Resources (5):** `nyc://zones`, `nyc://live-metrics`, `nyc://demand-forecast`, `nyc://fleet-status`, `nyc://operational-policies`
- **Prompts (4):** `daily_operations_report`, `fleet_optimization`, `surge_analysis`, `incident_analysis`

---

## Environment Variables

Copy [.env.example](.env.example) to `.env`:

| Variable | Description | Default / Notes |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | Groq API key (`gsk_...` from [console.groq.com](https://console.groq.com)) | Empty / invalid key triggers grounded SOP fallback |
| `REQUIRE_AUTH` | Enforce `X-API-Key` or Bearer JWT on `/api/v1/*` | `false` (dev), set `true` in production |
| `OPS_API_KEY` | Admin API key header (`X-API-Key`) | `uber-ops-dev-key` |
| `JWT_SECRET` | HS256 signing secret for Bearer JWT tokens | Change in production |
| `DATABASE_URL` | SQLAlchemy DB URL | `sqlite:///./uber_ops.db` locally; PostgreSQL in Docker |
| `REDIS_HOST` / `REDIS_PORT` | Redis connection settings | `127.0.0.1` / `6379` |
| `OPS_BACKEND_URL` | FastAPI URL used by MCP tools | `http://127.0.0.1:8001` (local) / `http://backend:8000` (Docker) |
| `MCP_SERVER_URL` | Streamable-HTTP MCP endpoint (blank uses `stdio`) | `http://127.0.0.1:8090/mcp` or blank |
| `ENABLE_SEMANTIC_RAG` | Enable Sentence Transformers + FAISS index | `true` (`false` uses fast BM25+TF-IDF+RRF) |
| `TOMTOM_KEY` / `TICKETMASTER_KEY` | Optional live traffic & events keys for `data_worker` | Falls back gracefully if omitted |

---

## Quick Start (Docker Compose)

1. **Configure `.env`**
   ```bash
   cp .env.example .env
   ```
2. **Start the 7-service stack** (`postgres`, `redis`, `backend`, `mcp-server`, `ai-agent-service`, `data_worker`, `frontend`)
   ```bash
   docker compose up --build
   ```
3. **Open the services**
   - **Streamlit Command Center:** http://localhost:8501
   - **FastAPI OpenAPI Docs:** http://localhost:8000/docs
   - **MCP Streamable HTTP:** http://localhost:8090/mcp

---

## Running Locally (Without Docker)

1. **Create virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
   pip install -r backend/requirements.txt -r frontend/requirements.txt -r data_worker/requirements.txt
   ```
   *(SQLAlchemy automatically uses `./uber_ops.db` SQLite with WAL mode when `DATABASE_URL` is not PostgreSQL, and Redis connections automatically use a negative circuit breaker + in-memory fallback if Redis is offline.)*

2. **Start the MCP Server (Optional — Streamable HTTP for fast agent calls)**
   ```powershell
   $env:OPS_BACKEND_URL="http://127.0.0.1:8001"
   $env:MCP_TRANSPORT="streamable-http"
   $env:MCP_HOST="127.0.0.1"
   $env:MCP_PORT="8090"
   python -m mcp_server.server
   ```
   *(If `MCP_SERVER_URL` is left unset, `OpsMCPClient` spawns `python -m mcp_server.server` over `stdio` automatically.)*

3. **Start the FastAPI Backend**
   ```powershell
   $env:OPS_BACKEND_URL="http://127.0.0.1:8001"
   $env:MCP_SERVER_URL="http://127.0.0.1:8090/mcp"
   uvicorn backend.main:app --host 127.0.0.1 --port 8001
   ```

4. **Start the Streamlit Frontend**
   ```powershell
   $env:BACKEND_URL="http://127.0.0.1:8001"
   $env:OPS_BACKEND_URL="http://127.0.0.1:8001"
   streamlit run frontend/streamlit_app.py --server.port 8501 --server.address 127.0.0.1
   ```

5. **Run Database Migrations (Optional for PostgreSQL)**
   ```bash
   alembic -c backend/database/alembic.ini upgrade head
   ```

6. **Run Automated Tests & 10-Scenario AI Evaluation**
   ```bash
   pytest -v
   ```

---

## Free-Tier Cloud Deployment Notes

- [render.yaml](render.yaml) configures free-tier `uber-ops-backend`, `uber-ops-frontend`, and `uber-ops-redis`.
- Free-tier web services sleep after inactivity (cold starts take ~30–60s) and have tight memory limits; set `ENABLE_SEMANTIC_RAG=false` if needed so `HybridRAGRetriever` uses lightweight `BM25 + TF-IDF + RRF` without loading `torch`.
- Persistent PostgreSQL, `mcp-server`, and `data_worker` require paid background worker/DB tiers on Render or full `docker compose up` locally/on a VM.
