import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import altair as alt
import datetime
import requests
import redis
import json
import os
import pytz
from sklearn.cluster import KMeans


def _load_local_env():
    """Load root .env into os.environ for local runs if variables are not already set."""
    env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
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

# ---------------------------------------------------------------------
# 0. CONFIG & CONNECTIONS
# ---------------------------------------------------------------------
st.set_page_config(page_title="NYC Ops Center", layout="wide")

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")
REDIS_HOST = os.getenv("REDIS_HOST", "redis")

try:
    cache = redis.Redis(host=REDIS_HOST, port=6379, db=0, decode_responses=True)
    cache.ping()
except:
    cache = None

# --- SMART PREDICTION FUNCTIONS ---
def _simulate_demand(h, t, w="Clear", e=0):
    base_demand = np.random.randint(40, 60)
    if 7 <= h <= 10:
        base_demand += np.random.randint(80, 120)
    elif 17 <= h <= 20:
        base_demand += np.random.randint(100, 150)
    elif h < 5:
        base_demand -= 20
    if t > 0.8:
        base_demand += 40
    if str(w).lower() in ("rain", "snow", "storm"):
        base_demand = int(base_demand * 1.2)
    base_demand += int(e) * 2
    return max(10, base_demand)


def get_prediction(loc_id, h, t, w, e, dow=-1):
    try:
        payload = {
            "location_id": int(loc_id),
            "hour": int(h),
            "traffic": float(t),
            "weather": str(w),
            "events": int(e),
            "day_of_week": int(dow),
        }
        r = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=3.0)
        if r.status_code == 200:
            return r.json()["prediction"], "ML Backend"
    except Exception:
        pass
    return _simulate_demand(h, t, w, e), "Simulation Fallback"


def get_batch_predictions(items):
    """Fetch predictions in a single batch call with simulation fallback."""
    try:
        r = requests.post(f"{BACKEND_URL}/predict/batch", json={"items": items}, timeout=5.0)
        if r.status_code == 200:
            preds = r.json().get("predictions", [])
            if len(preds) == len(items):
                return preds, "ML Backend"
    except Exception:
        pass
    return [
        _simulate_demand(item["hour"], item["traffic"], item["weather"], item["events"])
        for item in items
    ], "Simulation Fallback"


def get_simulated_traffic(hour):
    if 0 <= hour <= 5: return np.random.uniform(0.05, 0.15)
    elif 7 <= hour <= 10: return np.random.uniform(0.75, 0.90)
    elif 16 <= hour <= 23: return np.random.uniform(0.85, 0.98)
    else: return np.random.uniform(0.30, 0.50)

def get_live_metrics():
    defaults = {"events": 0, "weather": {"temp": 15, "condition": "Clear"}, "traffic": None}
    if not cache: return defaults
    try:
        d = cache.get("live_metrics")
        if d: return json.loads(d)
    except: pass
    return defaults

try:
    from chat_interface import get_llm_response
except ImportError:
    get_llm_response = lambda q, c, chat_history=None, return_metadata=False: (
        {"answer": "AI System Offline", "sources": []} if return_metadata else "AI System Offline"
    )

# ---------------------------------------------------------------------
# 1. EXACT NYC LAND COORDINATES
# ---------------------------------------------------------------------
ZONE_LOCATIONS = {
    1:  ("Newark Airport", 40.6895, -74.1745),
    2:  ("Jamaica Bay", 40.6062, -73.8343),
    3:  ("Bronx - Allerton", 40.8654, -73.8674),
    4:  ("Alphabet City", 40.7251, -73.9793),
    5:  ("Arden Heights", 40.5568, -74.1735),
    6:  ("Arrochar", 40.5966, -74.0702),
    7:  ("Astoria", 40.7644, -73.9235),
    8:  ("Astoria Park", 40.7797, -73.9221),
    12: ("Battery Park", 40.7033, -74.0170),
    13: ("Battery Park City", 40.7113, -74.0159),
    14: ("Bay Ridge", 40.6262, -74.0329),
    15: ("Bay Terrace", 40.7834, -73.7786),
    40: ("Brooklyn Heights", 40.6960, -73.9933),
    41: ("Central Park", 40.7829, -73.9654),
    42: ("Central Harlem", 40.8116, -73.9465),
    43: ("Central Park", 40.7829, -73.9654),
    48: ("Clinton East", 40.7634, -73.9936),
    50: ("Clinton West", 40.7648, -73.9967),
    61: ("Crown Heights", 40.6681, -73.9448),
    68: ("East Chelsea", 40.7465, -74.0014),
    79: ("East Village", 40.7273, -73.9872),
    87: ("Financial Dist N", 40.7075, -74.0113),
    88: ("Financial Dist S", 40.7042, -74.0119),
    132:("JFK Airport", 40.6413, -73.7781),
    138:("LaGuardia Airport", 40.7769, -73.8740),
    161:("Midtown Center", 40.7580, -73.9855),
    162:("Midtown East", 40.7549, -73.9715),
    163:("Midtown North", 40.7656, -73.9806),
    164:("Midtown South", 40.7493, -73.9880),
    230:("Times Square", 40.7589, -73.9851),
    231:("TriBeCa", 40.7163, -74.0086),
    236:("Upper East Side N", 40.7736, -73.9566),
    237:("Upper East Side S", 40.7644, -73.9644),
    249:("West Village", 40.7358, -74.0036),
    261:("World Trade Center", 40.7127, -74.0134)
}

zones_data = [{"LocationID": k, "Zone": v[0]} for k, v in ZONE_LOCATIONS.items()]
zones = pd.DataFrame(zones_data)

@st.cache_data
def get_safe_coords():
    return {k: (v[1], v[2]) for k, v in ZONE_LOCATIONS.items()}

zone_coords = get_safe_coords()

# ---------------------------------------------------------------------
# 2. UI STYLING
# ---------------------------------------------------------------------
st.markdown("""
    <style>
    .stApp { background-color: #0E1117; }
    
    /* Metrics and Cards */
    .metric-box {
        background-color: #1F2229; border-radius: 8px; border-left: 5px solid #29B5E8;
        padding: 15px; margin-bottom: 10px;
    }
    .metric-title { color: #A0A0A0; font-size: 12px; font-weight: 600; text-transform: uppercase; margin-bottom: 4px; }
    .metric-value { color: #FFFFFF; font-size: 26px; font-weight: 700; margin-bottom: 8px; }
    .badge-green { background-color: rgba(0, 255, 153, 0.15); color: #00FF99; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
    .badge-red { background-color: rgba(255, 80, 80, 0.15); color: #FF5050; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
    .info-card {
        background-color: #1F2229; border: 1px solid #363B47; border-radius: 12px;
        padding: 25px; height: 220px; display: flex; flex-direction: column; justify-content: space-between;
    }
    .card-header { color: #29B5E8; font-size: 20px; font-weight: 700; margin-bottom: 15px; }
    .revenue-text { color: #00FF99; font-size: 36px; font-weight: 800; text-align: right; }
    
    /* FORCE CHAT INPUT TO BOTTOM OF SIDEBAR */
    section[data-testid="stSidebar"] .stChatInput {
        position: fixed;
        bottom: 0px;
        width: 19rem;
        z-index: 999;
        background-color: #262730;
        padding-bottom: 1rem;
        padding-top: 1rem;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-bottom: 120px; 
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# 3. SIDEBAR & CONTROLS
# ---------------------------------------------------------------------
live = get_live_metrics()

if "calc_triggered" not in st.session_state:
    st.session_state["calc_triggered"] = False

if "chat_history" not in st.session_state or (st.session_state.chat_history and isinstance(st.session_state.chat_history[0], str)):
    st.session_state.chat_history = []

with st.sidebar:
    st.markdown("## Control Panel")
    use_live = st.toggle("Sync Live Time/Weather", True)
    
    if use_live:
        nyc_time = datetime.datetime.now(pytz.timezone('America/New_York'))
        h_curr = nyc_time.hour
        d_curr = nyc_time.date()
        w_curr = live['weather']['condition']
        temp_f = (live['weather']['temp'] * 9/5) + 32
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
        
    events = live.get('events', 0) if st.toggle("Live Events", True) else st.slider("Events", 0, 20, 2)
    
    st.divider()
    p_zone = st.selectbox("Pickup Zone", zones["Zone"].unique())
    d_zone = st.selectbox("Dropoff Zone", [z for z in zones["Zone"].unique() if z != p_zone])
    
    if st.button("Calculate Prediction", type="primary"):
        st.session_state["calc_triggered"] = True
    
    # --- CHAT UI (RAG OPS CO-PILOT) ---
    st.divider()
    st.subheader("🤖 Ops Co-Pilot (RAG)")
    
    if st.button("Clear Chat", type="secondary", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    chat_container = st.container(height=380)
    
    with chat_container:
        if not st.session_state.chat_history:
            st.info("👋 Hi! I'm your RAG Ops AI. Ask about demand, surge rules, zone playbooks, or driver staging.")
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("sources"):
                    with st.expander("Retrieved Ops Sources", expanded=False):
                        for src in message["sources"]:
                            st.caption(f"• **{src['title']}** ({src['category']})")
        st.markdown('<div style="height: 60px;"></div>', unsafe_allow_html=True)

    if prompt := st.chat_input("Ask Ops AI...", key="sidebar_chat"):
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

        saved_ops = st.session_state.get("ops_context", {})
        rag_context = {
            "hour": h_curr,
            "pickup": p_zone,
            "dropoff": d_zone,
            "weather": w_curr,
            "temp_f": f"{temp_f:.0f}",
            "traffic": traffic,
            "traffic_pct": int(traffic * 100),
            "events": events,
            "surge_active": "Yes" if (h_curr >= 22 or h_curr < 4 or w_curr in ["Rain", "Snow"]) else "No",
            **saved_ops,
        }

        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("Retrieving SOPs & Thinking..."):
                    result = get_llm_response(
                        prompt,
                        rag_context,
                        chat_history=st.session_state.chat_history,
                        return_metadata=True,
                    )
                    ai_response = result["answer"]
                    sources = result.get("sources", [])
                    st.markdown(ai_response)
                    if sources:
                        with st.expander("Retrieved Ops Sources", expanded=False):
                            for src in sources:
                                st.caption(f"• **{src['title']}** ({src['category']})")

        st.session_state.chat_history.append({"role": "user", "content": prompt})
        st.session_state.chat_history.append(
            {"role": "assistant", "content": ai_response, "sources": sources}
        )

# ---------------------------------------------------------------------
# 4. MAIN DASHBOARD
# ---------------------------------------------------------------------
st.title("Uber Operations Command Center")

if st.session_state["calc_triggered"]:

    p_id = int(zones[zones["Zone"] == p_zone]["LocationID"].values[0])
    dow = d_curr.weekday()
    demand, pred_source = get_prediction(p_id, h_curr, traffic, w_curr, events, dow=dow)

    surge = 1.0
    if w_curr in ["Rain", "Snow"]: surge = 1.5
    if h_curr >= 22 or h_curr < 4: surge = max(surge, 2.0)

    active_drivers = int(demand * 1.2)
    est_revenue = demand * 25 * surge

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(f'<div class="metric-box"><div class="metric-title">Predicted Rides/Hr</div><div class="metric-value">{demand}</div><span class="badge-green">{pred_source.upper()}</span></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="metric-box"><div class="metric-title">Active Drivers</div><div class="metric-value">{active_drivers}</div><span class="badge-green">FLEET CAPACITY</span></div>', unsafe_allow_html=True)
    with c3: st.markdown(f'<div class="metric-box"><div class="metric-title">Live Traffic</div><div class="metric-value">{int(traffic*100)}%</div><span class="badge-red">CONGESTION</span></div>', unsafe_allow_html=True)
    with c4: st.markdown(f'<div class="metric-box"><div class="metric-title">Est. Revenue</div><div class="metric-value">${est_revenue:,.0f}</div><span class="badge-green">{surge}x SURGE</span></div>', unsafe_allow_html=True)

    st.markdown("---")

    # ---------------------------------------------------------------------
    # 5. MAP VISUALIZATION
    # ---------------------------------------------------------------------
    st.subheader("Live Demand Heatmap")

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
    map_preds, _ = get_batch_predictions(map_items)
    map_df["demand"] = map_preds

    active_df = map_df[map_df['demand'] > 10].copy()
    layers = []

    if not active_df.empty:
        points = []
        for _, r in active_df.iterrows():
            count = int(r['demand'] / 5) 
            for _ in range(max(1,count)):
                points.append([r['lat'] + np.random.normal(0, 0.002), r['lon'] + np.random.normal(0, 0.002)])
        
        pts = pd.DataFrame(points, columns=["lat", "lon"])
        n_clusters = min(60, len(pts)//10 + 1)
        kmeans = KMeans(n_clusters=n_clusters, n_init=10).fit(pts)
        pts['cluster'] = kmeans.labels_
        
        clusters = pts.groupby('cluster').agg({'lat':'mean', 'lon':'mean', 'cluster':'count'}).rename(columns={'cluster':'count'})
        clusters['norm'] = (clusters['count'] / 50).clip(upper=1.0)
        clusters['radius'] = (clusters['norm'] * 400) + 30
        
        def get_color(row):
            if row['norm'] > 0.45: return [255, 50, 50, 200]
            if row['norm'] > 0.25: return [255, 165, 0, 200]
            return [0, 255, 100, 180]
            
        clusters['color'] = clusters.apply(get_color, axis=1)

        layers = [
            pdk.Layer(
                "ScatterplotLayer",
                data=clusters,
                get_position=["lon", "lat"],
                get_radius="radius",
                get_fill_color="color",
                pickable=True,
                opacity=0.8,
                stroked=True,
                filled=True,
                radius_scale=1,
                radius_min_pixels=3, 
                radius_max_pixels=40,
            )
        ]

    st.pydeck_chart(pdk.Deck(
        initial_view_state=pdk.ViewState(latitude=40.73, longitude=-73.98, zoom=11, pitch=40),
        layers=layers,
        tooltip={"text": "Cluster Intensity: {count}"}
    ))

    if active_df.empty:
        st.warning("Low Demand Period - No clusters to display.")

    st.markdown("---")
    
    col_l, col_r = st.columns(2)
    
    with col_l:
        st.markdown(f"""
        <div class="info-card">
            <div class="card-header">Route Logistics</div>
            <p style="color:#A0A0A0; margin:0;">Origin: <span style="color:white; font-weight:600;">{p_zone}</span></p>
            <p style="color:#A0A0A0; margin:0;">Destination: <span style="color:white; font-weight:600;">{d_zone}</span></p>
            <hr style="border-color:#363B47;">
            <p style="color:#A0A0A0; margin:0;">Applied Surge: <span style="color:#00FF99; font-weight:700;">{surge:.1f}x</span></p>
        </div>
        """, unsafe_allow_html=True)

    with col_r:
        rev_est = demand * 25.0 * surge
        st.markdown(f"""
        <div class="info-card">
            <div class="card-header">Financial Projection</div>
            <p style="color:#A0A0A0; margin:0;">Hourly Demand: <span style="color:white; font-weight:600;">{demand} rides</span></p>
            <div style="margin-top:auto;">
                <p style="color:#A0A0A0; font-size:12px; text-align:right; margin:0;">EST. REVENUE</p>
                <p class="revenue-text">${rev_est:,.2f}</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("24-Hour Demand Forecast")
    
    # Cached Data for Graph
    @st.cache_data
    def get_daily_forecast(date_obj, loc_id, weather_condition, active_events):
        seed = int(date_obj.strftime("%Y%m%d"))
        np.random.seed(seed)
        day_of_week = date_obj.weekday()
        items = [
            {
                "location_id": int(loc_id),
                "hour": int(h),
                "traffic": float(get_simulated_traffic(h)),
                "weather": str(weather_condition),
                "events": int(active_events),
                "day_of_week": int(day_of_week),
            }
            for h in range(24)
        ]
        preds, _ = get_batch_predictions(items)
        return pd.DataFrame([{"Hour": h, "Demand": preds[h]} for h in range(24)])

    graph_df = get_daily_forecast(d_curr, p_id, w_curr, events)

    top_zones_df = map_df.sort_values("demand", ascending=False).head(3)[["Zone", "demand"]].rename(columns={"demand": "Demand"})
    peak_row = graph_df.loc[graph_df["Demand"].idxmax()]
    st.session_state["ops_context"] = {
        "demand": demand,
        "active_drivers": active_drivers,
        "surge": surge,
        "est_revenue": f"${est_revenue:,.2f}",
        "prediction_source": pred_source,
        "top_zones": top_zones_df.to_dict("records"),
        "forecast_peak_hour": int(peak_row["Hour"]),
        "forecast_peak_demand": int(peak_row["Demand"]),
    }
    
    chart = alt.Chart(graph_df).mark_line(
        color='#29B5E8', point=True
    ).encode(
        x=alt.X('Hour:O', title='Hour of Day'),
        y=alt.Y('Demand:Q', title='Predicted Demand'),
        tooltip=['Hour', 'Demand']
    ).properties(height=350)
    
    st.altair_chart(chart, use_container_width=True)

    st.markdown("---")
    st.caption("System Architecture: Frontend (Streamlit) -> Microservice API (FastAPI) -> Random Forest Engine -> Redis Cache")

else:
    st.info("Select parameters in the sidebar and click 'Calculate Prediction' to view the dashboard.") 