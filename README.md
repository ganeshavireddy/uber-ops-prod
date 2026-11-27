# Uber Ops AI — Agentic Intelligence & Fleet Optimization Platform

An agentic AI-powered **NYC Ride-Hailing Operations Command Center** built on top of `uber-ops-prod`. It combines **scikit-learn ML demand forecasting**, **Groq Llama 3.3 70B reasoning**, **Hybrid FAISS + BM25 + RRF RAG**, a dedicated **`mcp 2.x` (`MCPServer`) server**, a **LangGraph multi-agent supervisor**, **SciPy/Greedy fleet optimization**, **Redis live telemetry**, **PostgreSQL/SQLAlchemy persistence**, and an **automated 10-scenario AI Evaluation Center**.

---

## Live Deployment (Render)

| Service | Live URL | Notes |
| :--- | :--- | :--- |
| **Streamlit Command Center (7 Views)** | https://uber-ops-frontend-3voi.onrender.com/ | Interactive PyDeck heatmap, 24h forecast, Fleet/Surge Intelligence, AI Co-Pilot, Incident & Evaluation Centers |
| **FastAPI Backend API** | https://uber-ops-backend-uosf.onrender.com/ | Health check (`/`), `/health`, `/ready`, `/metrics`, `/api/v1/*` |
| **Swagger / OpenAPI Docs** | https://uber-ops-backend-uosf.onrender.com/docs | Interactive API documentation & schema explorer |

> *Note: Hosted on Render's Free tier—services spin down after ~15 minutes of inactivity, so the first request after sleep can take ~30–50 seconds to wake.*

---

## System Architecture

See [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) and [docs/ARCHITECTURE_AUDIT.md](docs/ARCHITECTURE_AUDIT.md) for deep technical details.

### End-to-End Platform Architecture

```text
+----------------------------------------------------------------------------------+
|                    Streamlit Command Center (frontend:8501)                      |
|  1. Command Center   2. Demand Intelligence   3. Fleet Intelligence              |
|  4. Surge Intelligence   5. AI Ops Co-Pilot   6. Incident Center   7. AI Eval    |
+----------------------------------------+-----------------------------------------+
                                         | HTTPS / REST (X-API-Key / JWT)
                                         v
+----------------------------------------------------------------------------------+
|                     FastAPI Modular Gateway (backend:8000)                       |
|  Auth & RBAC | Rate Limiter | Request-ID Tracing | Centralized Error Handling    |
|  Routers: /api/v1/{predictions, forecasts, fleet, analytics, rag, agent}         |
+---------------+------------------------+-------------------------+---------------+
                |                        |                         |
                v                        v                         v
+-------------------------------+ +---------------------+ +------------------------+
|  ML & Optimization Services   | | LangGraph Multi-    | | Persistence & Cache    |
|  - RandomForestRegressor      | | Agent Orchestrator  | | - PostgreSQL / SQLite  |
|  - 36 NYC Taxi Zones          | | - Supervisor Agent  | |   (Conversations,      |
|  - FleetOptimizer (SciPy LP / | | - 5 Specialist      | |    Incidents, Fleet,   |
|    Greedy, Human-Approval)    | |   Agents (Cond.     | |    Tool Logs, Evals)   |
+-------------------------------+ |   Routing & Memory) | | - Redis (live_metrics, |
                                  +----------+----------+ |   Forecasts, Limits)   |
                                             |            +-----------^------------+
                                             | MCP Protocol           | Polls 15m
                                             v                        |
                                  +---------------------+ +-----------+------------+
                                  | MCPServer (mcp 2.x) | | Background Data Worker |
                                  | - 16 Typed Tools    | | - Open-Meteo (Weather) |
                                  | - 5 nyc:// Resources| | - TomTom (Traffic)     |
                                  | - 4 Prompt Templates| | - Ticketmaster (Events)|
                                  +---------------------+ +------------------------+
```

### Multi-Agent LangGraph Orchestration Flow

```text
User Query (with session_id)
   │
   ▼
[Supervisor Plan Node] ──(prompt injection / off-topic?)──► Safe Refusal / Block
   │
   ▼ (Intent Classification → Select ONLY relevant specialist agents)
   ├──► [Weather & Traffic Agent] ──► MCP: get_live_weather, get_live_traffic, get_active_events
   ├──► [Demand Intelligence Agent] ─► MCP: get_citywide_demand, identify_demand_hotspots, get_24h_forecast
   ├──► [Fleet Optimization Agent] ──► MCP: get_fleet_status, recommend_fleet_rebalance (SciPy LP / Greedy)
   ├──► [Revenue Intelligence Agent] ► MCP: calculate_surge, estimate_hourly_revenue
   └──► [Operations Knowledge Agent] ► Hybrid RAG + MCP: search_ops_knowledge
   │
   ▼
[Supervisor Aggregate Node]
   ├──► Groq Llama 3.3 70B synthesis (or deterministic grounded fallback)
   ├──► Citation & Numeric Grounding Validation
   └──► OpsStructuredReport + Persisted DB Conversation & Tool Logs
```

---

## Hybrid RAG Architecture (`ai_engine/rag/`)

The **AI Operations Co-Pilot** uses a two-source Hybrid Retrieval-Augmented Generation pipeline that grounds every answer in **static NYC operational SOPs** and **live real-time telemetry/forecasts**:

```text
User Query + Live Context (Zone, Hour, Weather, Traffic, Events, Demand)
   │
   ├──► [1. Query Understanding & Security Guard]
   │       Sanitize input, detect prompt-injection patterns, enrich query with
   │       active pickup zone, weather, and congestion state.
   │
   ├──► [2. Parallel Hybrid Retrieval (13 Operational Documents)]
   │       ├── Dense Semantic Path: Sentence Transformers (`all-MiniLM-L6-v2`) + FAISS (`IndexFlatIP`)
   │       │   *(Automatically switches to TF-IDF cosine similarity when `ENABLE_SEMANTIC_RAG=false`)*
   │       └── Sparse Lexical Path: BM25 (`BM25Okapi`) keyword scoring
   │
   ├──► [3. Reciprocal Rank Fusion (RRF) + Operational-State Boosting]
   │       RRF(k=60) fuses Dense + BM25 rankings, applies metadata filters (`category`),
   │       deduplicates by doc ID, and boosts critical active conditions:
   │         • Traffic ≥ 75%       → boosts `sop-high-traffic`
   │         • Rain / Snow / Storm → boosts `sop-weather-safety` & `sop-surge-pricing`
   │         • Events ≥ 3          → boosts `sop-events-dispatch`
   │         • Zone match          → boosts matching NYC Zone Playbook
   │
   ├──► [4. Dynamic Live Context Injection & Compression]
   │       Generates `live-telemetry` and `live-hotspots` context documents from
   │       verified ML predictions and Redis/Open-Meteo data; extracts top sentences.
   │
   ├──► [5. Grounded LLM Generation (`ai_engine/llm/`)]
   │       Wraps user input and retrieved docs in `<UNTRUSTED_*>` delimiters alongside
   │       `<VERIFIED_TELEMETRY_AND_TOOLS>`, calling Groq `llama-3.3-70b-versatile`
   │       with retries, timeouts, and deterministic grounded fallback.
   │
   └──► [6. Citation & Numerical Grounding Validator (`citation_validator.py`)]
           Verifies cited SOP IDs (`[sop-*]`) exist in retrieved context and checks
           numbers in the response against verified tool/telemetry outputs.
```

### Operational Knowledge Base (13 Documents)
1. `sop-surge-pricing` — Dynamic Surge Pricing & Driver Incentive Protocol
2. `sop-high-traffic` — High Congestion (>75%) Routing & Staging SOP
3. `sop-weather-safety` — Inclement Weather Operations (Rain, Snow, Storm)
4. `zone-airports` — Airport Operations: JFK (#132), LaGuardia (#138), Newark (#1)
5. `zone-midtown` — Midtown Core: Times Square (#230), Midtown (#161–164)
6. `zone-downtown-fidi` — Lower Manhattan: FiDi (#87, #88), WTC (#261), TriBeCa (#231), Battery Park (#12, #13)
7. `zone-nightlife-villages` — Nightlife & Dining Hubs: East/West Village (#79, #249), Alphabet City (#4), Chelsea (#68)
8. `zone-outer-boroughs-uptown` — Uptown & Outer Boroughs: UES (#236, #237), Harlem (#42), Astoria (#7), Brooklyn/Crown Heights (#40, #61)
9. `sop-events-dispatch` — Major Events & Ticketmaster Surge Dispatch Protocol
10. `sop-fleet-balancing` — Fleet Capacity & Supply-Demand Rebalancing Guide
11. `sop-driver-utilization` — Driver Utilization & Deadhead Minimization Playbook
12. `sop-emergency-response` — Emergency Response, Bridge/Tunnel Closures & Transit Outages
13. `sop-revenue-optimization` — Revenue Optimization & Pricing Scenario Guidelines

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
│   ├── main.py                  # FastAPI entrypoint, correlation IDs, legacy + /api/v1/* routers
│   ├── core/                    # Settings, JSON correlation logger, API key/JWT auth, rate limiter
│   ├── database/                # SQLAlchemy models, session (Postgres/SQLite WAL), Alembic migrations
│   ├── routes/                  # predictions, fleet, analytics, rag, agent, monitoring routers
│   ├── schemas/                 # Pydantic v2 request/response contracts
│   ├── services/                # demand_service, fleet_optimizer, telemetry_service, analytics_service, zones
│   ├── src/                     # ML training pipeline (train_enhanced_model.py) & offline helpers
│   ├── Dockerfile               # Full Docker image (includes sentence-transformers & FAISS)
│   ├── Dockerfile.render        # Lightweight Render Free-tier Docker image
│   └── requirements-render.txt  # Render Free-tier dependency list (BM25 + TF-IDF + RRF)
├── mcp_server/
│   ├── server.py     # Dedicated MCPServer (stdio / streamable-http on port 8090)
│   ├── tools/        # 16 typed Demand, Weather/Traffic, Fleet, Financial & RAG tools
│   └── resources/    # 5 nyc:// resources & 4 MCP prompt templates
├── frontend/
│   ├── streamlit_app.py              # 7-tab Command Center + sidebar controls & quick chat
│   ├── components/api_client.py      # Backend/Redis client with circuit breaker & fallback
│   ├── components/dashboard_views.py # All 7 dashboard section renderers
│   ├── chat_interface.py             # Sidebar RAG Co-Pilot orchestration
│   ├── rag_engine.py                 # Hybrid RAG wrapper (ai_engine + TF-IDF fallback)
│   └── ops_knowledge_base.py         # Base 10 NYC operational playbooks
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

- [render.yaml](render.yaml) configures free-tier `uber-ops-backend` (using `backend/Dockerfile.render`), `uber-ops-frontend` (`frontend/Dockerfile`), and `uber-ops-redis`.
- Free-tier web services sleep after inactivity (cold starts take ~30–50s) and have a 512 MB RAM cap; `Dockerfile.render` sets `ENABLE_SEMANTIC_RAG=false` so `HybridRAGRetriever` uses lightweight `BM25 + TF-IDF + RRF` without loading `torch`.
- Persistent PostgreSQL, `mcp-server`, and `data_worker` require paid background worker/DB tiers on Render or full `docker compose up` locally/on a VM.
