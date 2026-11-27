import datetime
import os
import sys
import pandas as pd
import pytz
import streamlit as st

FRONTEND_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(FRONTEND_DIR, ".."))
for p in (FRONTEND_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_local_env():
    """Load root .env into os.environ for local runs if variables are not already set."""
    env_path = os.path.join(ROOT_DIR, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_local_env()

st.set_page_config(page_title="NYC Ops Center — Uber Ops AI", layout="wide")

from backend.services.zones import ZONE_LOCATIONS
from components.api_client import api_client
from components.dashboard_views import (
    render_ai_copilot_page,
    render_command_center,
    render_demand_intelligence,
    render_evaluation_center,
    render_fleet_intelligence,
    render_incident_center,
    render_surge_intelligence,
)

try:
    from chat_interface import get_llm_response
except ImportError:
    get_llm_response = lambda q, c, chat_history=None, return_metadata=False: (
        {"answer": "AI System Offline", "sources": []} if return_metadata else "AI System Offline"
    )

zones = pd.DataFrame([{"LocationID": k, "Zone": v[0]} for k, v in sorted(ZONE_LOCATIONS.items())])
zone_coords = {k: (v[1], v[2]) for k, v in ZONE_LOCATIONS.items()}


def get_simulated_traffic(hour: int) -> float:
    if 0 <= hour <= 5:
        return 0.12
    if 7 <= hour <= 10:
        return 0.82
    if 16 <= hour <= 23:
        return 0.88
    return 0.42


st.markdown(
    """
    <style>
    .stApp { background-color: #0E1117; }
    .metric-box {
        background-color: #1F2229; border-radius: 8px; border-left: 5px solid #29B5E8;
        padding: 15px; margin-bottom: 10px;
    }
    .metric-title { color: #A0A0A0; font-size: 12px; font-weight: 600; text-transform: uppercase; margin-bottom: 4px; }
    .metric-value { color: #FFFFFF; font-size: 24px; font-weight: 700; margin-bottom: 8px; }
    .badge-green { background-color: rgba(0, 255, 153, 0.15); color: #00FF99; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
    .badge-red { background-color: rgba(255, 80, 80, 0.15); color: #FF5050; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
    .info-card {
        background-color: #1F2229; border: 1px solid #363B47; border-radius: 12px;
        padding: 25px; height: 220px; display: flex; flex-direction: column; justify-content: space-between;
    }
    .card-header { color: #29B5E8; font-size: 20px; font-weight: 700; margin-bottom: 15px; }
    </style>
    """,
    unsafe_allow_html=True,
)

live = api_client.get_live_metrics()
if "calc_triggered" not in st.session_state:
    st.session_state["calc_triggered"] = True
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.markdown("## Control Panel")
    use_live = st.toggle("Sync Live Time/Weather", True)

    if use_live:
        nyc_time = datetime.datetime.now(pytz.timezone("America/New_York"))
        h_curr = nyc_time.hour
        d_curr = nyc_time.date()
        w_curr = live["weather"]["condition"]
        temp_f = (live["weather"]["temp"] * 9 / 5) + 32
        st.info(f"LIVE: {nyc_time.strftime('%I:%M %p')} | Temp: {temp_f:.0f}F")
    else:
        d_curr = st.date_input("Select Date", datetime.date.today())
        h_curr = st.slider("Hour of Day", 0, 23, 18)
        w_curr = st.selectbox("Weather", ["Clear", "Rain", "Snow"])
        temp_f = 65.0

    simulated_traffic_val = get_simulated_traffic(h_curr)
    live_traffic_val = live.get("traffic")
    if st.toggle("Live / Smart Traffic", True):
        traffic = float(live_traffic_val) if (use_live and isinstance(live_traffic_val, (int, float)) and live_traffic_val > 0) else simulated_traffic_val
    else:
        traffic = st.slider("Traffic Level", 0.0, 1.0, simulated_traffic_val)

    events = live.get("events", 0) if st.toggle("Live Events", True) else st.slider("Events", 0, 20, 2)

    st.divider()
    p_zone = st.selectbox("Pickup Zone", zones["Zone"].unique(), index=list(zones["Zone"].unique()).index("Times Square") if "Times Square" in zones["Zone"].values else 0)
    d_zone = st.selectbox("Dropoff Zone", [z for z in zones["Zone"].unique() if z != p_zone])

    if st.button("Calculate Prediction", type="primary", use_container_width=True):
        st.session_state["calc_triggered"] = True

    st.divider()
    st.subheader("🤖 Quick Ops Co-Pilot")
    if st.button("Clear Sidebar Chat", type="secondary", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    chat_container = st.container(height=280)
    with chat_container:
        if not st.session_state.chat_history:
            st.info("Ask quick questions or open the **AI Operations Co-Pilot** tab for full LangGraph + MCP traces.")
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if prompt := st.chat_input("Quick Ops question...", key="sidebar_chat"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        rag_context = {
            "hour": h_curr,
            "pickup": p_zone,
            "dropoff": d_zone,
            "weather": w_curr,
            "temp_f": f"{temp_f:.0f}",
            "traffic": traffic,
            "traffic_pct": int(traffic * 100),
            "events": events,
            **st.session_state.get("ops_context", {}),
        }
        res = get_llm_response(prompt, rag_context, chat_history=st.session_state.chat_history, return_metadata=True)
        st.session_state.chat_history.append({"role": "assistant", "content": res["answer"], "sources": res.get("sources", [])})
        st.rerun()

# ---------------------------------------------------------------------
# MAIN COMMAND CENTER NAVIGATION (7 VIEWS)
# ---------------------------------------------------------------------
st.title("Uber Ops AI — Command Center & Fleet Intelligence")

p_id = int(zones[zones["Zone"] == p_zone]["LocationID"].values[0])
dow = d_curr.weekday()
demand, pred_source = api_client.predict_single(p_id, h_curr, traffic, w_curr, events, dow=dow)

surge = 1.0
if w_curr in ["Rain", "Snow", "Storm"]:
    surge = 1.5
if h_curr >= 22 or h_curr < 4:
    surge = max(surge, 2.0)

map_df = zones.copy()
map_df["coords"] = map_df["LocationID"].map(zone_coords)
map_df["lat"] = map_df["coords"].apply(lambda x: x[0])
map_df["lon"] = map_df["coords"].apply(lambda x: x[1])
map_items = [
    {
        "location_id": int(loc_id),
        "hour": int(h_curr),
        "traffic": float(traffic),
        "weather": str(w_curr),
        "events": int(events),
        "day_of_week": int(dow),
    }
    for loc_id in map_df["LocationID"]
]
map_preds, _ = api_client.predict_batch(map_items)
map_df["demand"] = map_preds
map_df_sorted = map_df.sort_values("demand", ascending=False).reset_index(drop=True)

forecast_items = [
    {
        "location_id": int(p_id),
        "hour": int(h),
        "traffic": float(get_simulated_traffic(h)),
        "weather": str(w_curr),
        "events": int(events),
        "day_of_week": int(dow),
    }
    for h in range(24)
]
fc_preds, _ = api_client.predict_batch(forecast_items)
graph_df = pd.DataFrame([{"Hour": h, "Demand": fc_preds[h]} for h in range(24)])

st.session_state["ops_context"] = {
    "demand": demand,
    "active_drivers": int(demand * 1.2),
    "surge": surge,
    "est_revenue": f"${demand * 25 * surge:,.2f}",
    "prediction_source": pred_source,
    "top_zones": map_df_sorted.head(3)[["Zone", "demand"]].rename(columns={"demand": "Demand"}).to_dict("records"),
    "forecast_peak_hour": int(graph_df.loc[graph_df["Demand"].idxmax()]["Hour"]),
    "forecast_peak_demand": int(graph_df["Demand"].max()),
}

tabs = st.tabs(
    [
        "1. Command Center",
        "2. Demand Intelligence",
        "3. Fleet Intelligence",
        "4. Surge Intelligence",
        "5. AI Operations Co-Pilot",
        "6. Incident Center",
        "7. AI Evaluation Center",
    ]
)

with tabs[0]:
    render_command_center(p_zone, d_zone, demand, pred_source, traffic, w_curr, events, surge, map_df_sorted, h_curr)

with tabs[1]:
    render_demand_intelligence(map_df, graph_df, p_zone)

with tabs[2]:
    render_fleet_intelligence(h_curr, traffic, w_curr, events)

with tabs[3]:
    render_surge_intelligence(h_curr, w_curr, traffic, events)

with tabs[4]:
    render_ai_copilot_page(h_curr, p_zone, d_zone, w_curr, traffic, events)

with tabs[5]:
    render_incident_center(h_curr, traffic, w_curr, events)

with tabs[6]:
    render_evaluation_center()
