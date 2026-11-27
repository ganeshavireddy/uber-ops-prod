# Uber NYC Operations Command Center (`uber-ops-prod`)

An end-to-end ride-hailing operations dashboard and demand forecasting platform for New York City. It combines a **FastAPI + scikit-learn** demand prediction backend, a **Redis** live-metrics cache fed by a background **data worker**, and a **Streamlit + PyDeck + Altair** command center featuring an upgraded **RAG-powered Ops Co-Pilot**.

---

## Architecture

```text
+-------------------+       POST /predict       +-------------------------+
|  Streamlit UI     | ------------------------> |  FastAPI Backend        |
|  (frontend:8501)  |       POST /predict/batch |  (backend:8000)         |
|  - PyDeck Map     |                           |  - RandomForestRegressor|
|  - 24h Forecast   |                           |  - Auto-trains model.pkl|
|  - RAG Co-Pilot   |                           +-------------------------+
+-------------------+
         |  reads `live_metrics`
         v
+-------------------+       caches every 15m    +-------------------------+
|  Redis Cache      | <------------------------ |  Data Worker            |
|  (redis:6379)     |                           |  - Open-Meteo (Weather) |
+-------------------+                           |  - TomTom (Traffic)     |
                                                |  - Ticketmaster (Events)|
                                                +-------------------------+
```

### RAG Ops Co-Pilot (`frontend/rag_engine.py` & `frontend/ops_knowledge_base.py`)
The sidebar **Ops Co-Pilot** uses a Hybrid TF-IDF + Metadata-Boosted Retrieval-Augmented Generation (RAG) pipeline backed by Groq (`llama-3.3-70b-versatile`):
- **Static Operational Knowledge Base**: Curated NYC zone playbooks (Airports JFK/LGA/EWR, Midtown/Times Square, Financial District, Villages/Nightlife, Outer Boroughs) and SOPs (Surge Pricing, High Congestion >75%, Inclement Weather Safety, Events Dispatch, Fleet Rebalancing).
- **Live Telemetry Grounding**: Injects active zone predictions, citywide top-3 demand hotspots, 24-hour forecast peak, surge multiplier, weather, traffic, and event counts directly into retrieval.
- **Multi-Turn Memory & Source Transparency**: Retains recent conversation history and displays **Retrieved Ops Sources** under each assistant reply, with an automatic offline RAG playbook fallback if `GROQ_API_KEY` is unavailable.

---

## Project Structure

```text
uber-ops-prod/
├── backend/
│   ├── main.py                      # FastAPI server (/ , /predict , /predict/batch)
│   ├── requirements.txt
│   ├── Dockerfile
│   └── src/
│       ├── train_enhanced_model.py  # Model training (NYC TLC parquet or synthetic baseline)
│       ├── data_loader.py           # Optional offline TLC + weather preprocessing
│       ├── feature_eng.py           # Feature engineering helpers
│       └── external_apis.py         # Weather/Traffic/Events helpers
├── data_worker/
│   ├── worker.py                    # 15-min background scheduler writing to Redis
│   ├── requirements.txt
│   ├── Dockerfile
│   └── src/external_apis.py         # Open-Meteo, TomTom, Ticketmaster clients
├── frontend/
│   ├── streamlit_app.py             # Main NYC Ops dashboard
│   ├── chat_interface.py            # Groq LLM + RAG prompt orchestration
│   ├── rag_engine.py                # TF-IDF + operational-state RAG retriever
│   ├── ops_knowledge_base.py        # NYC zone & dispatch SOP documents
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .streamlit/config.toml       # Dark theme configuration
├── docker-compose.yml               # Local 4-service orchestration
├── render.yaml                      # Render deployment blueprint
└── .env.example                     # Environment variable template
```

---

## Prerequisites

- **Option 1 (Recommended):** Docker & Docker Compose
- **Option 2 (Local Python):** Python 3.9+ and Redis (optional; frontend falls back gracefully if Redis is offline)
- **Groq API Key** (free tier available at [console.groq.com](https://console.groq.com)) for LLM responses in the Ops Co-Pilot
- *(Optional)* **TomTom** and **Ticketmaster** API keys for live traffic and NYC events

---

## Quick Start (Docker Compose)

1. **Clone the repository**
   ```bash
   git clone https://github.com/ganeshavireddy/uber-ops-prod.git
   cd uber-ops-prod
   ```

2. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your `GROQ_API_KEY` (plus optional `TOMTOM_KEY` and `TICKETMASTER_KEY`).

3. **Build and run all services**
   ```bash
   docker compose up --build
   ```
   > On first startup, if `backend/model.pkl` is not present, the backend automatically trains a baseline `RandomForestRegressor` and saves `model.pkl`.

4. **Open the app**
   - **Streamlit Dashboard:** [http://localhost:8501](http://localhost:8501)
   - **FastAPI Docs (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Running Locally Without Docker

Open three terminals from the repository root (`uber-ops-prod/`):

### 1. Start Redis (Optional for live weather/traffic/events caching)
```bash
docker run -p 6379:6379 redis:alpine
```
*(If Redis is not running, the frontend automatically falls back to default/simulated weather and traffic.)*

### 2. Start the FastAPI Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Start the Data Worker *(Optional, requires Redis)*
```bash
cd data_worker
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Set REDIS_HOST=localhost (and optional TOMTOM_KEY, TICKETMASTER_KEY)
python worker.py
```

### 4. Start the Streamlit Frontend
```bash
cd frontend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Set environment variables and run Streamlit:
- **Windows (PowerShell):**
  ```powershell
  $env:BACKEND_URL="http://localhost:8000"
  $env:REDIS_HOST="localhost"
  $env:GROQ_API_KEY="your_groq_api_key_here"
  streamlit run streamlit_app.py
  ```
- **macOS / Linux:**
  ```bash
  export BACKEND_URL=http://localhost:8000
  export REDIS_HOST=localhost
  export GROQ_API_KEY=your_groq_api_key_here
  streamlit run streamlit_app.py
  ```

---

## Using the Dashboard & Ops Co-Pilot

1. In the left sidebar, toggle **Sync Live Time/Weather** (or switch off to simulate a custom date, hour, and weather condition).
2. Choose a **Pickup Zone** and **Dropoff Zone**, then click **Calculate Prediction**.
3. Explore the **KPI cards**, **PyDeck Demand Cluster Map**, **Route & Revenue cards**, and **24-Hour Demand Forecast**.
4. Ask the **Ops Co-Pilot (RAG)** in the sidebar (e.g., *"How should we stage drivers in Midtown right now?"* or *"Should we adjust surge during rain?"*) and expand **Retrieved Ops Sources** to inspect the SOPs and live telemetry used.

---

## Training on Real NYC TLC Parquet Data (Optional)

1. Download NYC Yellow Taxi trip data (e.g., `yellow_tripdata_2024-01.parquet`) from the [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) page.
2. Place the `.parquet` file(s) inside `backend/data/raw/`.
3. Run:
   ```bash
   cd backend
   python -m src.train_enhanced_model
   ```
   This regenerates `backend/model.pkl` using average hourly trip counts from the real dataset.
