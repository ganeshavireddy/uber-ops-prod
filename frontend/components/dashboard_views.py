"""Modular dashboard view renderers for the 7 Uber Ops AI operational sections."""

from typing import Any, Dict, List
import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from sklearn.cluster import KMeans

from components.api_client import api_client


def render_command_center(
    p_zone: str,
    d_zone: str,
    demand: int,
    pred_source: str,
    traffic: float,
    w_curr: str,
    events: int,
    surge: float,
    map_df: pd.DataFrame,
    h_curr: int,
) -> None:
    active_drivers = int(demand * 1.2)
    est_revenue = demand * 25.0 * surge
    city_total = int(map_df["demand"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="metric-box"><div class="metric-title">Zone Rides/Hr ({p_zone})</div>'
            f'<div class="metric-value">{demand}</div><span class="badge-green">{pred_source.upper()}</span></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-box"><div class="metric-title">Citywide Demand (36 Zones)</div>'
            f'<div class="metric-value">{city_total:,}</div><span class="badge-green">SIM. FLEET ~{active_drivers}</span></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-box"><div class="metric-title">Live Traffic / Weather</div>'
            f'<div class="metric-value">{int(traffic * 100)}% | {w_curr}</div><span class="badge-red">{events} EVENTS</span></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="metric-box"><div class="metric-title">Zone Est. Revenue</div>'
            f'<div class="metric-value">${est_revenue:,.0f}</div><span class="badge-green">{surge}x SURGE</span></div>',
            unsafe_allow_html=True,
        )

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="card-header">Route Logistics</div>
                <p style="color:#A0A0A0; margin:0;">Origin: <span style="color:white; font-weight:600;">{p_zone}</span></p>
                <p style="color:#A0A0A0; margin:0;">Destination: <span style="color:white; font-weight:600;">{d_zone}</span></p>
                <hr style="border-color:#363B47;">
                <p style="color:#A0A0A0; margin:0;">Applied Surge: <span style="color:#00FF99; font-weight:700;">{surge:.2f}x</span></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="card-header">Top High-Demand Zones (Hour {h_curr:02d}:00)</div>
                <p style="color:#A0A0A0; margin:0;">#1: <span style="color:white; font-weight:600;">{map_df.iloc[0]['Zone']} ({map_df.iloc[0]['demand']} rides/hr)</span></p>
                <p style="color:#A0A0A0; margin:0;">#2: <span style="color:white; font-weight:600;">{map_df.iloc[1]['Zone']} ({map_df.iloc[1]['demand']} rides/hr)</span></p>
                <p style="color:#A0A0A0; margin:0;">#3: <span style="color:white; font-weight:600;">{map_df.iloc[2]['Zone']} ({map_df.iloc[2]['demand']} rides/hr)</span></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Active Operational Alerts")
    inc_res = api_client.get_json(
        "/api/v1/analytics/incidents",
        params={"hour": h_curr, "traffic": traffic, "weather": w_curr, "events": events},
    )
    incidents = inc_res.get("incidents", [])
    if incidents:
        for inc in incidents[:4]:
            st.warning(f"**[{inc['severity'].upper()}] {inc['title']}** — {inc['recommendation']}")
    else:
        st.success("No active critical incidents detected for current operating parameters.")


def render_demand_intelligence(map_df: pd.DataFrame, graph_df: pd.DataFrame, p_zone: str) -> None:
    st.subheader("Live 36-Zone Demand Heatmap (KMeans Clustered)")
    active_df = map_df[map_df["demand"] > 10].copy()
    layers = []

    if not active_df.empty:
        rng = np.random.default_rng(42)
        points = []
        for _, r in active_df.iterrows():
            count = int(r["demand"] / 5)
            for _ in range(max(1, count)):
                points.append([r["lat"] + rng.normal(0, 0.002), r["lon"] + rng.normal(0, 0.002)])
        pts = pd.DataFrame(points, columns=["lat", "lon"])
        n_clusters = min(60, len(pts) // 10 + 1)
        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42).fit(pts)
        pts["cluster"] = kmeans.labels_

        clusters = pts.groupby("cluster").agg({"lat": "mean", "lon": "mean", "cluster": "count"}).rename(columns={"cluster": "count"})
        clusters["norm"] = (clusters["count"] / 50).clip(upper=1.0)
        clusters["radius"] = (clusters["norm"] * 400) + 30
        clusters["color"] = clusters["norm"].apply(
            lambda n: [255, 50, 50, 200] if n > 0.45 else ([255, 165, 0, 200] if n > 0.25 else [0, 255, 100, 180])
        )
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

    st.pydeck_chart(
        pdk.Deck(
            initial_view_state=pdk.ViewState(latitude=40.73, longitude=-73.98, zoom=11, pitch=40),
            layers=layers,
            tooltip={"text": "Cluster Intensity: {count}"},
        )
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"24-Hour Demand Forecast ({p_zone})")
        chart = (
            alt.Chart(graph_df)
            .mark_line(color="#29B5E8", point=True)
            .encode(x=alt.X("Hour:O", title="Hour of Day"), y=alt.Y("Demand:Q", title="Predicted Demand"), tooltip=["Hour", "Demand"])
            .properties(height=320)
        )
        st.altair_chart(chart, use_container_width=True)

    with col_b:
        st.subheader("Top 10 NYC Zones Comparison")
        top10 = map_df.sort_values("demand", ascending=False).head(10)
        bar = (
            alt.Chart(top10)
            .mark_bar(color="#00FF99")
            .encode(x=alt.X("demand:Q", title="Predicted Rides/Hr"), y=alt.Y("Zone:N", sort="-x", title=""), tooltip=["Zone", "demand"])
            .properties(height=320)
        )
        st.altair_chart(bar, use_container_width=True)


def render_fleet_intelligence(h_curr: int, traffic: float, w_curr: str, events: int) -> None:
    st.subheader("Fleet Intelligence & Supply-Demand Optimization")
    st.info("Note: Driver availability figures below are explicitly simulated baseline estimates, not live Uber driver GPS telemetry.")

    method = st.radio("Optimization Method", ["scipy", "greedy"], horizontal=True)
    fleet_status = api_client.get_json(
        "/api/v1/fleet/status",
        params={"hour": h_curr, "traffic": traffic, "weather": w_curr, "events": events},
    )
    if fleet_status.get("error"):
        st.error(f"Could not fetch fleet status: {fleet_status['error']}")
        return

    summary = fleet_status.get("summary", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Citywide Demand", summary.get("total_predicted_demand", 0))
    c2.metric("Simulated Drivers", summary.get("total_simulated_drivers", 0))
    c3.metric("Estimated Unmet Demand", summary.get("total_unmet_demand", 0))
    c4.metric("Avg Fleet Utilization", f"{summary.get('avg_fleet_utilization_pct', 0)}%")

    zones_df = pd.DataFrame(fleet_status.get("zones", []))
    if not zones_df.empty:
        st.dataframe(
            zones_df[["zone", "predicted_demand", "simulated_available_drivers", "demand_driver_ratio", "net_gap", "utilization_pct", "status"]],
            use_container_width=True,
            height=280,
        )

    if st.button("Generate Rebalancing Plan", type="primary"):
        plan = api_client.post_json(
            "/api/v1/fleet/rebalance",
            {"hour": h_curr, "traffic": traffic, "weather": w_curr, "events": events, "method": method},
        )
        st.session_state["latest_rebalance_plan"] = plan

    plan = st.session_state.get("latest_rebalance_plan")
    if plan and not plan.get("error"):
        st.success(
            f"Batch `{plan['batch_id']}` ({plan['method_used']}): Recommends moving **{plan['total_drivers_recommended_to_move']} drivers** "
            f"to cut unmet demand from **{plan['unmet_demand_before']}** to **{plan['estimated_unmet_demand_after']}** rides/hr. "
            f"Status: **{plan['approval_status']}**"
        )
        recs = plan.get("recommendations", [])
        if recs:
            st.dataframe(pd.DataFrame(recs)[["from_zone", "to_zone", "drivers_to_move", "distance_km", "estimated_travel_min", "estimated_unmet_reduction", "explanation"]], use_container_width=True)
        if st.button("Operator Approve Rebalancing Plan"):
            app_res = api_client.post_json(
                "/api/v1/fleet/rebalance",
                {"hour": h_curr, "traffic": traffic, "weather": w_curr, "events": events, "method": method, "approve_batch_id": plan["batch_id"]},
            )
            st.toast(f"Approved batch {plan['batch_id']}: {app_res.get('approval_status')}")


def render_surge_intelligence(h_curr: int, w_curr: str, traffic: float, events: int) -> None:
    st.subheader("Surge Intelligence & Pricing Simulator")
    rev_data = api_client.get_json(
        "/api/v1/analytics/revenue",
        params={"top_n": 36, "hour": h_curr, "weather": w_curr, "traffic": traffic, "events": events},
    )
    if rev_data.get("error"):
        st.error(rev_data["error"])
        return

    c1, c2 = st.columns(2)
    c1.metric("Total Est. Hourly Revenue", f"${rev_data.get('total_estimated_hourly_revenue', 0):,.2f}")
    c2.metric("Average NYC Surge", f"{rev_data.get('average_surge_multiplier', 1.0)}x")

    sim_fare = st.slider("Scenario Base Fare ($)", 15, 50, 25)
    zones_df = pd.DataFrame(rev_data.get("zones", []))
    if not zones_df.empty:
        zones_df["scenario_revenue"] = (zones_df["predicted_demand"] * sim_fare * zones_df["surge_multiplier"]).round(2)
        st.dataframe(zones_df[["zone", "predicted_demand", "surge_multiplier", "estimated_revenue", "scenario_revenue"]], use_container_width=True, height=340)


def render_ai_copilot_page(h_curr: int, p_zone: str, d_zone: str, w_curr: str, traffic: float, events: int) -> None:
    st.subheader("AI Operations Co-Pilot (LangGraph + MCP + Hybrid RAG)")

    if "copilot_session_id" not in st.session_state:
        st.session_state["copilot_session_id"] = f"ui-session-{np.random.randint(1000, 9999)}"
    if "copilot_messages" not in st.session_state:
        st.session_state["copilot_messages"] = []

    examples = [
        "Analyze NYC ride demand for the next three hours and recommend where to deploy drivers.",
        "Which five zones require additional drivers?",
        "What is the effect of rain on demand and safety?",
        "Recommend fleet redistribution around JFK.",
        "Estimate tonight's revenue and surge multipliers.",
    ]
    st.caption("Quick Operational Prompts:")
    cols = st.columns(len(examples))
    selected_example = None
    for idx, ex in enumerate(examples):
        if cols[idx].button(ex[:28] + "...", key=f"ex_btn_{idx}", help=ex):
            selected_example = ex

    for msg in st.session_state["copilot_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                meta = msg["meta"]
                with st.expander("MCP Tool Execution & Agent Trace", expanded=False):
                    st.write("**Selected Agents:**", meta.get("selected_agents", []))
                    st.write("**Latency (ms):**", meta.get("total_latency_ms"))
                    st.json(meta.get("tools_executed", []))
                with st.expander("Retrieved Operational Sources & Structured Report", expanded=False):
                    st.json(meta.get("structured_report", {}))

    user_q = st.chat_input("Ask the Multi-Agent Ops Co-Pilot...", key="main_copilot_input") or selected_example
    if user_q:
        st.session_state["copilot_messages"].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Supervisor coordinating Specialist Agents, MCP Tools & Hybrid RAG..."):
                res = api_client.post_json(
                    "/api/v1/agent/chat",
                    {
                        "query": user_q,
                        "session_id": st.session_state["copilot_session_id"],
                        "hour": h_curr,
                        "pickup_zone": p_zone,
                        "dropoff_zone": d_zone,
                        "weather": w_curr,
                        "traffic": traffic,
                        "events": events,
                    },
                    timeout=45.0,
                )
                if res.get("error"):
                    ans = f"Backend Agent Error: {res['error']}"
                    meta = {}
                else:
                    ans = res.get("answer", "")
                    meta = res
                st.markdown(ans)
                if meta:
                    st.caption(
                        f"Agents: {', '.join(meta.get('selected_agents', []))} | "
                        f"Confidence: {meta.get('structured_report', {}).get('confidence', 'N/A')} | "
                        f"Latency: {meta.get('total_latency_ms', 0)} ms"
                    )
        st.session_state["copilot_messages"].append({"role": "assistant", "content": ans, "meta": meta})


def render_incident_center(h_curr: int, traffic: float, w_curr: str, events: int) -> None:
    st.subheader("Incident & Safety Command Center")
    res = api_client.get_json(
        "/api/v1/analytics/incidents",
        params={"hour": h_curr, "traffic": traffic, "weather": w_curr, "events": events},
    )
    incidents = res.get("incidents", [])
    if not incidents:
        st.success("All corridors clear — no active traffic, weather, event, or extreme-demand incidents.")
        return
    for inc in incidents:
        with st.container(border=True):
            st.markdown(f"### [{inc['severity'].upper()}] {inc['title']}")
            st.write(f"**Zone:** {inc['zone_name']} | **Category:** `{inc['category']}`")
            st.write(inc["description"])
            st.info(f"**Recommended Action:** {inc['recommendation']}")


def render_evaluation_center() -> None:
    st.subheader("AI Evaluation & Observability Center")
    st.caption("Displays measured evaluation metrics from actual evaluation runs and logged agent/MCP executions.")

    if st.button("Run 10-Scenario Evaluation Suite Now", type="primary"):
        with st.spinner("Running 10 deterministic RAG + MCP + LangGraph evaluation scenarios..."):
            run_res = api_client.post_json("/api/v1/analytics/evaluation/run", {}, timeout=90.0)
            if run_res.get("error"):
                st.error(run_res["error"])
            else:
                st.success(f"Completed evaluation run `{run_res['run_id']}` across {run_res['total_scenarios']} scenarios.")

    eval_data = api_client.get_json("/api/v1/analytics/evaluation", params={"limit": 50})
    metrics_data = api_client.get_json("/metrics")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MCP Tool Calls Logged", metrics_data.get("total_mcp_tool_calls", 0))
    c2.metric("MCP Tool Success Rate", f"{metrics_data.get('mcp_tool_success_rate', 1.0) * 100:.1f}%")
    c3.metric("Avg Agent Latency", f"{metrics_data.get('avg_agent_latency_ms', 0)} ms")
    c4.metric("Logged Conversations", metrics_data.get("total_agent_conversations", 0))

    rows = eval_data.get("results", [])
    if rows:
        df = pd.DataFrame(rows)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Retrieval Precision", f"{df['retrieval_precision'].mean():.3f}")
        m2.metric("Retrieval Recall", f"{df['retrieval_recall'].mean():.3f}")
        m3.metric("Numeric Faithfulness", f"{df['faithfulness'].mean():.3f}")
        m4.metric("Task Completion Rate", f"{df['task_completed'].mean() * 100:.1f}%")

        st.dataframe(
            df[["run_id", "scenario_name", "retrieval_precision", "retrieval_recall", "faithfulness", "answer_relevance", "tool_selection_accuracy", "tool_success", "task_completed", "latency_ms", "token_count", "estimated_cost_usd", "used_fallback"]],
            use_container_width=True,
        )
    else:
        st.info("No evaluation runs logged yet. Click **Run 10-Scenario Evaluation Suite Now** to generate measured metrics.")
