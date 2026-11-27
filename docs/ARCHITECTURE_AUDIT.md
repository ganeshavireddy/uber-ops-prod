# Architecture & Technical Audit — `uber-ops-prod`

**Audit Date:** 2026-11-27  
**Repository:** `c:\Users\ganes\uber-ops-prod`  
**Goal:** Baseline audit prior to upgrading into **Uber Ops AI — Agentic Intelligence & Fleet Optimization Platform**.

---

## 1. Existing Architecture Discovered

The repository currently uses a **4-service microservice layout** orchestrated via `docker-compose.yml` (and partially described in `render.yaml`):

1. **`frontend` (Streamlit + PyDeck + Altair + LangChain/Groq + TF-IDF RAG)**
   - [frontend/streamlit_app.py](file:///c:/Users/ganes/uber-ops-prod/frontend/streamlit_app.py): Single-file dashboard (`~475` lines) covering sidebar controls, 4 KPI cards, a K-Means clustered `pydeck` demand map across 36 NYC taxi zones (`ZONE_LOCATIONS`), route/revenue summary cards, a 24-hour Altair demand line chart, and a sidebar RAG chat UI.
   - [frontend/ops_knowledge_base.py](file:///c:/Users/ganes/uber-ops-prod/frontend/ops_knowledge_base.py): 10 curated NYC operational SOP & zone playbook documents (`OPS_KNOWLEDGE_DOCS`).
   - [frontend/rag_engine.py](file:///c:/Users/ganes/uber-ops-prod/frontend/rag_engine.py): `OpsRAGEngine` using scikit-learn `TfidfVectorizer` (unigrams + bigrams) cosine similarity with operational-state boosting plus dynamically generated `live-telemetry` and `live-citywide-forecast` documents.
   - [frontend/chat_interface.py](file:///c:/Users/ganes/uber-ops-prod/frontend/chat_interface.py): `get_llm_response()` integrating `ChatGroq` (`llama-3.3-70b-versatile`), multi-turn history (last 6 messages), source citation metadata, and an offline RAG SOP fallback.

2. **`backend` (FastAPI + scikit-learn)**
   - [backend/main.py](file:///c:/Users/ganes/uber-ops-prod/backend/main.py): Exposes `GET /`, `POST /predict`, and `POST /predict/batch`. Auto-trains `backend/model.pkl` via `train_model()` on startup if missing.
   - [backend/src/train_enhanced_model.py](file:///c:/Users/ganes/uber-ops-prod/backend/src/train_enhanced_model.py): Trains a `RandomForestRegressor` (`n_estimators=100, max_depth=20`) on 9 features (`PULocationID`, `hour`, `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`, `traffic_congestion`, `weather_main_Rain`, `active_events`) using NYC TLC `.parquet` files in `backend/data/raw/` or a synthetic fallback generator.
   - Legacy/offline scripts: [backend/src/data_loader.py](file:///c:/Users/ganes/uber-ops-prod/backend/src/data_loader.py), [backend/src/feature_eng.py](file:///c:/Users/ganes/uber-ops-prod/backend/src/feature_eng.py), [backend/src/model_train.py](file:///c:/Users/ganes/uber-ops-prod/backend/src/model_train.py), [backend/src/visualize.py](file:///c:/Users/ganes/uber-ops-prod/backend/src/visualize.py), [backend/src/external_apis.py](file:///c:/Users/ganes/uber-ops-prod/backend/src/external_apis.py).

3. **`data_worker` (Background Polling Scheduler)**
   - [data_worker/worker.py](file:///c:/Users/ganes/uber-ops-prod/data_worker/worker.py): Polls every 15 minutes using `schedule` and writes JSON to Redis key `live_metrics`.
   - [data_worker/src/external_apis.py](file:///c:/Users/ganes/uber-ops-prod/data_worker/src/external_apis.py): Calls Open-Meteo (weather, keyless), TomTom (traffic flow, requires `TOMTOM_KEY`), and Ticketmaster (NYC Sports events, requires `TICKETMASTER_KEY`).

4. **`redis` (`redis:alpine`)**
   - In-memory key-value store bridging `data_worker` and `frontend` (`live_metrics`).

---

## 2. Current Functionality (Verified Working & To Preserve)

- **ML Demand Prediction:** `GET /`, `POST /predict`, and `POST /predict/batch` run against `backend/model.pkl` (verified live on `127.0.0.1:8001`).
- **36 NYC Zones:** `ZONE_LOCATIONS` in [frontend/streamlit_app.py](file:///c:/Users/ganes/uber-ops-prod/frontend/streamlit_app.py) and `KNOWN_ZONES` in [backend/src/train_enhanced_model.py](file:///c:/Users/ganes/uber-ops-prod/backend/src/train_enhanced_model.py).
- **Dashboard Visualizations:** 4 KPI cards, PyDeck `ScatterplotLayer` with KMeans clustering, route/revenue projection cards, and Altair 24-hour forecast chart (verified live on `127.0.0.1:8501`).
- **RAG Ops Co-Pilot:** TF-IDF retrieval over 10 SOPs + live telemetry injection + Groq `llama-3.3-70b-versatile` + offline SOP fallback.
- **External Data Ingestion:** Open-Meteo, TomTom, and Ticketmaster client implementations in `data_worker`.

---

## 3. Technical Debt, Bugs & Missing Capabilities

### A. Architectural & Code Duplication Issues
- **Duplicated `src/` modules across `backend/` and `data_worker/`:** `data_worker/src/feature_eng.py` and `data_worker/src/train_enhanced_model.py` are stale duplicates not used by `worker.py`, and `backend/src/external_apis.py` differs completely from `data_worker/src/external_apis.py` (uses OpenWeatherMap + NYC Open Data speed sensors instead of Open-Meteo + TomTom).
- **Legacy unused scripts in `backend/src/`:** `model_train.py`, `data_loader.py`, `feature_eng.py`, and `visualize.py` use incompatible feature lists (`is_morning_rush`, `is_evening_rush`) compared to `train_enhanced_model.py`.
- **Monolithic frontend:** All UI state, CSS, data tables, map rendering, forecasting, and chat orchestration live inside `frontend/streamlit_app.py`.
- **No persistent relational database:** No PostgreSQL/SQLAlchemy/Alembic persistence for conversations, incidents, fleet recommendations, tool traces, or evaluation runs.
- **No MCP server, no LangGraph orchestrator, no Fleet Optimizer service, no Evaluation framework.**

### B. Broken / Incomplete Integrations & Deployment Gaps
- **`render.yaml` drift:** Missing `data_worker` service, missing `TOMTOM_KEY`/`TICKETMASTER_KEY`, missing `REDIS_HOST` on `frontend`, and unused `REDIS_HOST`/`GROQ_API_KEY` on `backend`.
- **Local environment constraints:** Docker (`docker`), PostgreSQL (`psql`), and `redis-server` are not installed on the current host, so local development must support graceful SQLite/in-memory fallbacks when Docker/Postgres/Redis are absent, while `docker-compose.yml` wires full `redis` + `postgres` + `mcp-server` + `ai-agent-service`.
- **Groq API Key mismatch in local `.env`:** The configured key begins with `grok_...`, which `api.groq.com` rejects with `401 Unauthorized` (Groq expects `gsk_...`), causing the Ops Co-Pilot to run in offline RAG fallback mode until a valid `gsk_...` key is set.
- **Simulated fleet & dropoff gaps:** Active drivers are computed via a trivial formula (`int(demand * 1.2)`), which always assumes a 20% surplus and prevents realistic undersupplied-zone detection. Dropoff zone selection is not factored into route distance/duration or zone rebalancing.

### C. Security Issues
- **No API authentication or authorization:** `backend/main.py` endpoints are completely unauthenticated; no API key/JWT, RBAC, or rate limiting.
- **No prompt-injection or citation validation guards:** `chat_interface.py` passes raw user queries and retrieved text directly into the prompt without delimiter isolation, input sanitization, or post-generation numeric verification.
- **No request ID / correlation tracing or centralized exception middleware.**

### D. Performance & Reliability Issues
- **KMeans & point-jitter recomputation on every Streamlit rerun:** `streamlit_app.py` regenerates synthetic jitter points and fits `KMeans` on every interaction/chat message without caching.
- **No Redis connection recovery or circuit breakers:** `streamlit_app.py` connects to Redis once at module import (`cache = redis.Redis(...)`); if Redis restarts, `cache` stays `None` or fails until app restart.
- **Synchronous `requests` calls & no retries/backoff:** External APIs and LLM calls lack structured retry/backoff policies and request correlation logging.
- **Unpinned dependencies:** `requirements.txt` files across all services lack version pins, risking breaking upgrades (`numpy 2.x`, `pandas 3.x`, `langchain 1.x`).
- **Large artifact:** `backend/model.pkl` is ~46 MB (`max_depth=20`, 100 trees) and takes several seconds to initialize worker threads on first prediction on Windows.

---

## 4. Recommended Improvements & Target Architecture

| Layer | Current State | Target State |
| :--- | :--- | :--- |
| **Backend API (`backend/`)** | Single `main.py` with `/`, `/predict`, `/predict/batch` | Modular FastAPI routers under `/api/v1/{predictions,forecasts,agent,fleet,analytics,rag}` + `/health`, `/ready`, `/metrics`, Pydantic schemas, API key/JWT auth, rate limiting, request IDs, backward-compatible legacy routes |
| **Database & Cache** | Redis only (single key `live_metrics`) | Redis (telemetry, forecast cache, session cache, rate limits) + PostgreSQL via SQLAlchemy + Alembic migrations (with local SQLite fallback when Postgres URL is not set) |
| **AI / LLM (`ai_engine/llm/`)** | `ChatGroq` inside `frontend/chat_interface.py` | Centralized `LLMProvider`, prompt templates with injection guards, Pydantic structured outputs, retry/timeout/fallback handling, token/latency tracking |
| **RAG (`ai_engine/rag/`)** | TF-IDF + keyword boost on 10 docs | Hybrid retrieval: Sentence Transformers (`all-MiniLM-L6-v2`) + FAISS + BM25 + Reciprocal Rank Fusion (RRF) + metadata filtering + reranking + citation validation |
| **MCP Server (`mcp_server/`)** | None | Dedicated FastMCP server exposing typed Demand, Weather/Traffic, Fleet, Financial, and RAG tools, `nyc://` resources, and prompt templates connected to FastAPI & Redis |
| **Multi-Agent (`ai_engine/agents/`)** | Single-turn/history prompt | LangGraph Supervisor + 5 Specialist Agents (Demand, Fleet, Weather/Traffic, Revenue, Operations Knowledge) with conditional routing and session-isolated memory |
| **Fleet Optimizer (`backend/services/`)** | `int(demand * 1.2)` | `fleet_optimizer.py` using demand-to-driver ratios, distance/traffic weights, Greedy + `scipy.optimize` allocation, explicit simulation vs. telemetry labels, human-approval gates |
| **Frontend (`frontend/`)** | Single `streamlit_app.py` | Multi-page / tabbed Command Center, Demand, Fleet, Surge, AI Co-Pilot (with tool trace & citations), Incident Center, and AI Evaluation Center |
| **Evaluation & Tests (`ai_engine/evaluation/`, `tests/`)** | None | Automated 10-scenario evaluation suite (retrieval P/R, faithfulness, tool accuracy, latency, cross-session isolation) + `pytest` unit/integration suite |

---

## 5. Phased Implementation Plan (Vertical Slice First)

1. **Phase 1 (Complete):** Repository audit & `docs/ARCHITECTURE_AUDIT.md`.
2. **Phase 2 — Modular FastAPI + DB Foundation + Fleet Optimizer (Milestone 1 Core):**
   - Modularize `backend/` (`routes/`, `schemas/`, `services/`, `database/`), preserve `/`, `/predict`, `/predict/batch`, add `/api/v1/*` endpoints, structured logging, request IDs, auth middleware, and SQLAlchemy models (Postgres + SQLite local fallback) + Alembic.
   - Implement `backend/services/fleet_optimizer.py` with explicit simulated driver supply baselines and SciPy/Greedy rebalancing.
3. **Phase 3 — LLM Provider + Hybrid RAG (`ai_engine/`):**
   - Build `ai_engine/llm/` (Groq provider abstraction, structured Pydantic outputs, retries/fallbacks) and `ai_engine/rag/` (FAISS + Sentence Transformers + BM25 + RRF + citation validation, with graceful TF-IDF/BM25 fallback if embedding weights aren't cached).
4. **Phase 4 — MCP Server (`mcp_server/`):**
   - Build FastMCP server (`tools/`, `resources/`, `prompts/`) backed by FastAPI & Redis, and wire real MCP client tool discovery/invocation for the agent layer.
5. **Phase 5 — LangGraph Multi-Agent Orchestrator (`ai_engine/agents/`) + Milestone 1 End-to-End Verification:**
   - Implement Supervisor + 5 Specialist Agents with conditional routing, session isolation, and tool-trace logging.
   - Verify the Milestone 1 query: *"Analyze NYC ride demand for the next three hours and recommend where to deploy drivers."*
6. **Phase 6 — Multi-Section Streamlit Dashboard (`frontend/`):**
   - Upgrade `streamlit_app.py` + `components/`/`pages/` into all 7 views while keeping PyDeck heatmap, KMeans clusters, 24h chart, and live controls intact.
7. **Phase 7 — AI Evaluation Framework & Test Suite (`ai_engine/evaluation/`, `tests/`):**
   - Implement the 10 deterministic evaluation scenarios, persist metrics to DB, surface them in the AI Evaluation Center, and add unit/integration `pytest` tests.
8. **Phase 8 — Docker Compose, Docs & Final Verification:**
   - Update `docker-compose.yml` (adding `postgres`, `mcp-server`, `ai-agent-service`, healthchecks, volumes), `.env.example`, `render.yaml`, `docs/SYSTEM_ARCHITECTURE.md`, and `README.md`.
