"""Accessible Streamlit + Folium Command Center UI for Emergency Response Coordination."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

# Ensure repo root is importable when launched via `streamlit run app/ui/dashboard.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from streamlit_folium import st_folium

from app.ui.api_client import BackendAPIError, CommandCenterAPIClient, DEFAULT_API_BASE_URL
from app.ui.geolocation import render_live_gps_reader
from app.ui.map_builder import ALL_MAP_LAYERS, build_command_map, format_danger_badge

load_dotenv(override=False)

st.set_page_config(
    page_title="Emergency Response & Supply Chain Command Center",
    page_icon=":material/emergency:",
    layout="wide",
)

COMMS_MODE_LABELS = {
    "INTERNET": "Internet (Live)",
    "BLE_MESH_QUEUE": "BLE Mesh Queue",
    "FM_BROADCAST_RECEIVE_ONLY": "FM Broadcast (Rx Only)",
}

VEHICLE_BADGES = {
    "standard_truck": ":material/local_shipping: Standard Truck",
    "4x4_high_clearance": ":material/directions_car: 4x4 High Clearance",
    "inflatable_boat": ":material/directions_boat: Inflatable Boat",
    "drone_airdrop": ":material/flight: Drone Airdrop",
}

ASSISTANT_SUGGESTIONS = {
    ":material/query_stats: Live status summary": "What is the current operational status?",
    ":material/play_arrow: Run dispatch cycle": "Run autonomous dispatch cycle now",
    ":material/flood: Simulate flash flood": "Simulate flash flood",
    ":material/bluetooth: Switch to BLE Mesh": "Switch comms mode to BLE Mesh",
}


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys once."""
    if "api_base_url" not in st.session_state:
        st.session_state.api_base_url = DEFAULT_API_BASE_URL
    if "operator_role" not in st.session_state:
        st.session_state.operator_role = "HQ_COMMANDER"
    if "selected_layers" not in st.session_state:
        st.session_state.selected_layers = list(ALL_MAP_LAYERS)
    if "assistant_messages" not in st.session_state:
        st.session_state.assistant_messages = []
    if "cached_state" not in st.session_state:
        st.session_state.cached_state = None
    if "last_error" not in st.session_state:
        st.session_state.last_error = None
    if "use_live_gps" not in st.session_state:
        st.session_state.use_live_gps = False
    if "live_gps_coords" not in st.session_state:
        st.session_state.live_gps_coords = None
    if "live_gps_error" not in st.session_state:
        st.session_state.live_gps_error = None
    if "live_vehicle_movement" not in st.session_state:
        st.session_state.live_vehicle_movement = False


def _get_client() -> CommandCenterAPIClient:
    return CommandCenterAPIClient(
        base_url=st.session_state.api_base_url,
        role=st.session_state.operator_role,
    )


def _refresh_state(client: CommandCenterAPIClient) -> dict | None:
    """Fetch live state from FastAPI backend, recording errors visibly."""
    try:
        state = client.get_state()
        st.session_state.cached_state = state
        st.session_state.last_error = None
        return state
    except BackendAPIError as exc:
        st.session_state.last_error = str(exc)
        return st.session_state.cached_state


def _run_action(action_fn, client: CommandCenterAPIClient, success_prefix: str = "") -> None:
    """Execute a backend API action, capture errors on-page, and refresh live state."""
    try:
        result = action_fn()
        st.session_state.last_error = None
        if success_prefix:
            st.session_state.last_action_notice = f"{success_prefix} {result.get('comms_mode', '')}".strip()
        _refresh_state(client)
    except BackendAPIError as exc:
        st.session_state.last_error = str(exc)


_init_session_state()

# ---------------------------------------------------------------------------
# Sidebar: Role & Backend Connection + AI Assistant Chat
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Command access & AI assistant")

    st.text_input(
        "FastAPI backend URL",
        key="api_base_url",
        help="URL of the running FastAPI backend server.",
    )
    st.selectbox(
        "Active operator role",
        options=["HQ_COMMANDER", "FIELD_RESPONDER", "SUPPLIER"],
        key="operator_role",
        help="Selects the X-Role header sent to the FastAPI backend.",
    )
    client = _get_client()

    if st.button(
        "Refresh live state",
        icon=":material/refresh:",
        width="stretch",
        key="btn_refresh_state",
    ):
        _refresh_state(client)
        st.rerun()

    st.divider()
    st.subheader("AI coordinator assistant")
    st.caption(
        "Ask live status questions or issue natural-language coordinator commands."
    )

    if not st.session_state.assistant_messages:
        picked_chip = st.pills(
            "Suggested assistant prompts",
            options=list(ASSISTANT_SUGGESTIONS.keys()),
            key="assistant_suggestion_pills",
        )
    else:
        picked_chip = None

    for msg in st.session_state.assistant_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if meta := msg.get("meta"):
                st.caption(meta)

    chat_prompt = st.chat_input(
        placeholder="Ask status or command coordinator (e.g., 'Approve pending dispatch')",
        key="sidebar_assistant_input",
    )
    effective_prompt = chat_prompt or (
        ASSISTANT_SUGGESTIONS[picked_chip] if picked_chip else None
    )

    if effective_prompt:
        st.session_state.assistant_messages.append(
            {"id": uuid.uuid4().hex, "role": "user", "content": effective_prompt}
        )
        try:
            reply = client.send_assistant_command(effective_prompt)
            plan = reply.get("action_plan", {})
            mode_note = "rule fallback" if reply.get("used_fallback") else "Gemini 3.8 Flash"
            meta_text = f"Action: {plan.get('action', 'query')} | Executed: {reply.get('executed')} | Engine: {mode_note}"
            st.session_state.assistant_messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": reply.get("message", "Command processed."),
                    "meta": meta_text,
                }
            )
            _refresh_state(client)
        except BackendAPIError as exc:
            st.session_state.assistant_messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": f"Action blocked or failed: {exc}",
                    "meta": "Error",
                }
            )
        st.rerun()

# ---------------------------------------------------------------------------
# Main Command Center Header & Initial Load
# ---------------------------------------------------------------------------
st.title("Emergency response & supply chain command center")
st.caption(
    "Accessible multi-agent coordination view with icon, pattern, and text-badge severity indicators."
)

state = _refresh_state(client) if st.session_state.cached_state is None else st.session_state.cached_state

if st.session_state.last_error:
    st.error(
        f"Backend error: {st.session_state.last_error}",
        title="Backend connection or authorization alert",
        icon=":material/error:",
    )

if state is None:
    st.warning(
        "Start the FastAPI backend (`uvicorn app.api.main:app --reload`) and click 'Refresh live state'.",
        title="Waiting for backend telemetry",
        icon=":material/cloud_off:",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Top Status Metrics & Active Incident Banners
# ---------------------------------------------------------------------------
comms_mode = state.get("comms_mode", "INTERNET")
offline_queue = state.get("offline_queue", [])
unsynced_count = sum(1 for p in offline_queue if not p.get("synced"))
hitl_pending_ids = state.get("hitl_pending_order_ids", [])
hq_pins = state.get("hq_pins", [])
weather = state.get("weather", {})
weather_sev = float(weather.get("severity", 0.0))

with st.container(horizontal=True):
    st.metric(
        "Weather severity",
        f"{weather_sev:.0f}% ({format_danger_badge(weather_sev).split()[0]})",
        delta=f"{weather.get('precipitation_mm_hr', 0.0):.0f} mm/hr rain",
        border=True,
    )
    st.metric(
        "HQ SOS & watchdog pins",
        str(len(hq_pins)),
        delta="ACTIVE ALERT" if hq_pins else "NOMINAL",
        border=True,
    )
    st.metric(
        "HITL approval holds",
        str(len(hitl_pending_ids)),
        delta="ACTION REQUIRED" if hitl_pending_ids else "CLEAR",
        border=True,
    )
    st.metric(
        "Comms mode",
        COMMS_MODE_LABELS.get(comms_mode, comms_mode),
        delta=f"{unsynced_count} unsynced packet(s)",
        border=True,
    )

if hq_pins:
    pin_lines = "; ".join(f"[{p['severity'].upper()}] {p['source_id']}: {p['reason']}" for p in hq_pins[-3:])
    st.error(
        pin_lines,
        title=f"HQ incident pins active ({len(hq_pins)})",
        icon=":material/notifications_active:",
    )

# ---------------------------------------------------------------------------
# Comms Mode Switcher + Live Disaster Simulator & Dispatch Controls
# ---------------------------------------------------------------------------
ctrl_left, ctrl_right = st.columns([1.1, 1.9], gap="medium")

with ctrl_left:
    with st.container(border=True):
        st.subheader("Comms mode & offline queue")
        selected_mode = st.segmented_control(
            "Select communications mode",
            options=["INTERNET", "BLE_MESH_QUEUE", "FM_BROADCAST_RECEIVE_ONLY"],
            format_func=lambda m: COMMS_MODE_LABELS.get(m, m),
            default=comms_mode,
            key="comms_mode_control",
        )
        if selected_mode and selected_mode != comms_mode:
            _run_action(lambda: client.set_comms_mode(selected_mode), client)
            st.rerun()

        st.caption(
            f"Queued packets: {len(offline_queue)} total | {unsynced_count} pending sync on Internet return."
        )
        if offline_queue:
            recent_pkt = offline_queue[-1]
            st.code(recent_pkt["compact_payload"], language=None)

with ctrl_right:
    with st.container(border=True):
        st.subheader("Live disaster simulator & coordinator")
        sim_cols = st.columns(6, gap="small")
        with sim_cols[0]:
            if st.button(
                "Run cycle",
                icon=":material/play_circle:",
                type="primary",
                width="stretch",
                key="btn_dispatch_cycle",
            ):
                _run_action(client.run_dispatch_cycle, client)
                st.rerun()
        with sim_cols[1]:
            if st.button(
                "Flash flood",
                icon=":material/flood:",
                width="stretch",
                key="btn_sim_flood",
            ):
                _run_action(lambda: client.simulate_event("flash_flood"), client)
                st.rerun()
        with sim_cols[2]:
            if st.button(
                "Camp surge",
                icon=":material/groups:",
                width="stretch",
                key="btn_sim_surge",
            ):
                _run_action(lambda: client.simulate_event("camp_surge"), client)
                st.rerun()
        with sim_cols[3]:
            if st.button(
                "Vehicle SOS",
                icon=":material/car_crash:",
                width="stretch",
                key="btn_sim_sos",
            ):
                _run_action(lambda: client.simulate_event("vehicle_sos"), client)
                st.rerun()
        with sim_cols[4]:
            if st.button(
                "Net outage",
                icon=":material/signal_wifi_off:",
                width="stretch",
                key="btn_sim_outage",
            ):
                _run_action(lambda: client.simulate_event("network_outage"), client)
                st.rerun()
        with sim_cols[5]:
            if st.button(
                "Reset",
                icon=":material/restart_alt:",
                width="stretch",
                key="btn_reset_scenario",
            ):
                _run_action(client.reset_scenario, client)
                st.rerun()

# ---------------------------------------------------------------------------
# 1-Click Human-in-the-Loop (HITL) Approval Cards
# ---------------------------------------------------------------------------
orders_by_id = {o["id"]: o for o in state.get("orders", [])}
active_routes = state.get("active_routes", {})

if hitl_pending_ids:
    st.subheader("Human-in-the-loop (HITL) high-risk dispatch approvals")
    hitl_cols = st.columns(min(3, len(hitl_pending_ids)), gap="medium")
    for idx, order_id in enumerate(hitl_pending_ids):
        order = orders_by_id.get(order_id)
        if not order:
            continue
        route = active_routes.get(order_id, {})
        max_danger = float(route.get("max_segment_danger_rate", 80.0))
        badge = format_danger_badge(max_danger)
        rec_vehicle = route.get("recommended_vehicle", "drone_airdrop")
        with hitl_cols[idx % len(hitl_cols)]:
            with st.container(border=True):
                st.warning(
                    f"Order {order_id} enters danger zone ({badge}). Operator sign-off required.",
                    title=f"HITL HOLD — {badge}",
                    icon=":material/gpp_maybe:",
                )
                st.markdown(
                    f"**Route:** `{order['origin_node_id']}` -> `{order['destination_node_id']}`  \n"
                    f"**Suggested vehicle:** {VEHICLE_BADGES.get(rec_vehicle, rec_vehicle)}  \n"
                    f"**Priority:** `{order['priority'].upper()}` | **Items:** {len(order['items'])}"
                )
                b_col1, b_col2 = st.columns(2, gap="small")
                with b_col1:
                    if st.button(
                        "Approve",
                        icon=":material/check_circle:",
                        type="primary",
                        width="stretch",
                        key=f"hitl_approve_{order_id}",
                    ):
                        _run_action(
                            lambda oid=order_id: client.approve_hitl(oid, st.session_state.operator_role),
                            client,
                        )
                        st.rerun()
                with b_col2:
                    if st.button(
                        "Reject",
                        icon=":material/cancel:",
                        width="stretch",
                        key=f"hitl_reject_{order_id}",
                    ):
                        _run_action(
                            lambda oid=order_id: client.reject_hitl(oid, st.session_state.operator_role),
                            client,
                        )
                        st.rerun()

# ---------------------------------------------------------------------------
# Live Geospatial Map (Folium) + Live GPS & Live Vehicle Movement Toggles
# ---------------------------------------------------------------------------
st.subheader("Live geospatial operations map")

toggle_col1, toggle_col2 = st.columns(2, gap="medium")
with toggle_col1:
    use_live_gps = st.toggle(
        "Use My Live GPS",
        key="use_live_gps",
        help="Use browser navigator.geolocation to plot your live responder coordinates on the map and attach them to SOS/field reports.",
    )
with toggle_col2:
    live_vehicle_movement = st.toggle(
        "Live Vehicle Movement",
        key="live_vehicle_movement",
        help="Advance dispatched vehicles along their safe route every 3 seconds.",
    )

if use_live_gps:
    gps_coords, gps_error = render_live_gps_reader(
        key="responder_live_gps",
        cached_coords=st.session_state.live_gps_coords,
        cached_error=st.session_state.live_gps_error,
    )
    st.session_state.live_gps_coords = gps_coords
    st.session_state.live_gps_error = gps_error
else:
    gps_coords = None

live_gps = gps_coords if use_live_gps else None

selected_layers = st.pills(
    "Filter map layers",
    options=ALL_MAP_LAYERS,
    selection_mode="multi",
    default=ALL_MAP_LAYERS,
    key="map_layer_pills",
)
active_layer_set = set(selected_layers) if selected_layers else set()

st.caption(
    "Legend (pattern + icon + text): Solid circles = Active danger zones | Dashed circles = Past danger zones | "
    "Dashed red lines = Blocked/High danger | Dotted blue lines = Rerouted | Solid green = Active safe path | "
    "Purple crosshair = My Live GPS."
)


def _render_map_view(
    map_state: dict,
    layers: set[str],
    responder_gps: dict | None,
) -> None:
    command_map = build_command_map(
        map_state,
        enabled_layers=layers,
        responder_gps=responder_gps,
    )
    st_folium(
        command_map,
        height=500,
        width=1100,
        returned_objects=[],
        key="main_command_map",
    )


@st.fragment(run_every=3)
def _live_vehicle_map_fragment(
    api_client: CommandCenterAPIClient,
    layers: set[str],
    responder_gps: dict | None,
) -> None:
    try:
        tick_info = api_client.tick_vehicle_movement(step_fraction=0.25)
        refreshed = _refresh_state(api_client) or st.session_state.cached_state
        advanced = tick_info.get("advanced_teams", [])
        delivered = tick_info.get("delivered_orders", [])
        st.caption(
            f"Live Vehicle Movement active (3s tick): {len(advanced)} team(s) moving | "
            f"{len(delivered)} order(s) delivered this tick."
        )
        if refreshed is not None:
            _render_map_view(refreshed, layers, responder_gps)
    except BackendAPIError as exc:
        st.warning(f"Vehicle movement tick paused: {exc}", icon=":material/warning:")
        if st.session_state.cached_state is not None:
            _render_map_view(st.session_state.cached_state, layers, responder_gps)


if live_vehicle_movement:
    _live_vehicle_map_fragment(client, active_layer_set, live_gps)
else:
    _render_map_view(state, active_layer_set, live_gps)

with st.expander("Accessible tabular view of nodes, danger zones, and corridors"):
    zone_risks = state.get("network_risk", {}).get("zone_risks", {})
    node_rows = [
        {
            "ID": n["id"],
            "Name": n["name"],
            "Type": n["node_type"],
            "Risk Badge": format_danger_badge(
                float(zone_risks.get(n["id"], {}).get("danger_rate", 0.0)),
                is_blocked=bool(zone_risks.get(n["id"], {}).get("is_blocked", False)),
                is_flooded=bool(zone_risks.get(n["id"], {}).get("is_flooded", False)),
            ),
            "Occupancy": f"{n['current_occupancy']}/{n['capacity']}",
        }
        for n in state.get("nodes", [])
    ]
    st.dataframe(
        pd.DataFrame(node_rows),
        width="stretch",
        hide_index=True,
        alt="Table of network nodes with non-color risk badges and occupancy counts.",
    )

# ---------------------------------------------------------------------------
# Operations Panels: Camps, Vehicles/Routes, Responder 2-Tap & SOS, Agent Log
# ---------------------------------------------------------------------------
tab_camps, tab_vehicles, tab_responder, tab_logs = st.tabs(
    [
        ":material/home: Camp burn-rate countdowns",
        ":material/local_shipping: Vehicles & active dispatches",
        ":material/sos: Responder 2-tap & SOS",
        ":material/forum: Agent activity & negotiation log",
    ]
)

with tab_camps:
    camp_assessments = state.get("camp_assessments", [])
    zone_risks = state.get("network_risk", {}).get("zone_risks", {})
    if not camp_assessments:
        st.info("No camp assessments available.")
    else:
        camp_cols = st.columns(min(3, len(camp_assessments)), gap="medium")
        for idx, camp in enumerate(camp_assessments):
            z_risk = zone_risks.get(camp["camp_id"], {})
            danger_rate = float(z_risk.get("danger_rate", 0.0))
            badge = format_danger_badge(
                danger_rate,
                is_blocked=bool(z_risk.get("is_blocked", False)),
                is_flooded=bool(z_risk.get("is_flooded", False)),
            )
            with camp_cols[idx % len(camp_cols)]:
                with st.container(border=True):
                    st.markdown(f"### {camp['camp_name']}")
                    st.caption(
                        f"Urgency: **{camp['urgency'].upper()}** | Risk: **{badge}** | "
                        f"Triage score: **{camp['triage_score']}/100**"
                    )
                    st.metric(
                        "Burn-rate countdown",
                        f"{camp['hours_remaining']} hrs left",
                        delta=f"Limiting: {camp['limiting_resource'].upper()} | {camp['rescued_headcount']} rescued",
                    )
                    st.markdown(
                        f"- Water deficit: **{camp['water_deficit_liters']} L** ({camp['water_hours_remaining']}h left)\n"
                        f"- Food deficit: **{camp['food_deficit_packs']} packs** ({camp['food_hours_remaining']}h left)\n"
                        f"- Medical deficit: **{camp['medical_deficit_kits']} kits** ({camp['medical_hours_remaining']}h left)"
                    )

with tab_vehicles:
    orders = state.get("orders", [])
    if not orders:
        st.info("No relief orders yet. Run a dispatch cycle to generate and route orders.")
    else:
        order_rows = []
        for order in orders:
            route = active_routes.get(order["id"], {})
            rec_v = route.get("recommended_vehicle", "unassigned")
            max_d = float(route.get("max_segment_danger_rate", 0.0))
            order_rows.append(
                {
                    "Order ID": order["id"],
                    "Corridor": " -> ".join(route.get("node_path", [order["origin_node_id"], order["destination_node_id"]])),
                    "Status": order["status"].upper(),
                    "Priority": order["priority"].upper(),
                    "Suggested Vehicle": rec_v,
                    "Assigned Team": order.get("assigned_team_id") or "UNASSIGNED",
                    "Corridor Risk": format_danger_badge(max_d) if route else "PENDING",
                    "Rerouted": "YES" if route.get("recalculated") else "NO",
                    "ETA (min)": route.get("estimated_time_minutes", 0.0),
                }
            )
        st.dataframe(
            pd.DataFrame(order_rows),
            width="stretch",
            hide_index=True,
            alt="Active and pending relief orders with suggested vehicle types and risk badges.",
        )

    st.subheader("Rescue team fleet telemetry")
    team_rows = [
        {
            "Team ID": t["id"],
            "Name": t["name"],
            "Status": t["status"].upper(),
            "Vehicle": t["vehicle_type"],
            "Cold Chain": "YES" if t["cold_chain_capable"] else "NO",
            "Assigned Order": t.get("assigned_order_id") or "NONE",
        }
        for t in state.get("teams", [])
    ]
    st.dataframe(
        pd.DataFrame(team_rows),
        width="stretch",
        hide_index=True,
        alt="Rescue team GPS fleet status, vehicle types, and cold-chain capability.",
    )

with tab_responder:
    r_col1, r_col2 = st.columns(2, gap="large")
    segments = state.get("segments", [])
    segment_ids = [s["id"] for s in segments]
    nodes = state.get("nodes", [])
    node_ids = [n["id"] for n in nodes]
    active_gps_tuple = (
        (float(live_gps["latitude"]), float(live_gps["longitude"]))
        if live_gps and "latitude" in live_gps and "longitude" in live_gps
        else None
    )
    if active_gps_tuple:
        st.info(
            f"Attaching live browser GPS ({active_gps_tuple[0]:.5f}, {active_gps_tuple[1]:.5f}) "
            "to SOS alerts and 2-tap field reports.",
            icon=":material/my_location:",
        )

    with r_col1:
        with st.container(border=True):
            st.subheader("Responder 2-tap field report")
            reporter_name = st.text_input(
                "Responder unit ID",
                value="field-unit-01",
                key="field_reporter_id",
            )
            target_segment = st.selectbox(
                "Tap 1: select road segment",
                options=segment_ids,
                key="field_report_segment",
            )
            st.caption("Tap 2: report live corridor condition:")
            tap_cols = st.columns(3, gap="small")
            with tap_cols[0]:
                if st.button(
                    "Flooded",
                    icon=":material/flood:",
                    width="stretch",
                    key="btn_tap_flooded",
                ):
                    _run_action(
                        lambda: client.submit_field_report(
                            reporter_name,
                            "Flooded",
                            segment_id=target_segment,
                            gps=active_gps_tuple,
                        ),
                        client,
                    )
                    st.rerun()
            with tap_cols[1]:
                if st.button(
                    "Blocked",
                    icon=":material/block:",
                    width="stretch",
                    key="btn_tap_blocked",
                ):
                    _run_action(
                        lambda: client.submit_field_report(
                            reporter_name,
                            "Blocked",
                            segment_id=target_segment,
                            gps=active_gps_tuple,
                        ),
                        client,
                    )
                    st.rerun()
            with tap_cols[2]:
                if st.button(
                    "Safe",
                    icon=":material/verified:",
                    width="stretch",
                    key="btn_tap_safe",
                ):
                    _run_action(
                        lambda: client.submit_field_report(
                            reporter_name,
                            "Safe",
                            segment_id=target_segment,
                            gps=active_gps_tuple,
                        ),
                        client,
                    )
                    st.rerun()

    with r_col2:
        with st.container(border=True):
            st.subheader("1-tap SOS & stalled-team watchdog")
            sos_node_id = st.selectbox(
                "Fallback node if Live GPS is off",
                options=node_ids,
                key="sos_node_select",
            )
            sos_desc = st.text_input(
                "Emergency description",
                value="Road collapse and medical evacuation requested",
                key="sos_description_input",
            )
            sos_btn_cols = st.columns(2, gap="small")
            with sos_btn_cols[0]:
                if st.button(
                    "Trigger 1-tap SOS",
                    icon=":material/sos:",
                    type="primary",
                    width="stretch",
                    key="btn_trigger_sos",
                ):
                    node_obj = next((n for n in nodes if n["id"] == sos_node_id), nodes[0])
                    sos_lat, sos_lon = (
                        active_gps_tuple
                        if active_gps_tuple
                        else (node_obj["gps"]["latitude"], node_obj["gps"]["longitude"])
                    )
                    _run_action(
                        lambda: client.trigger_sos(
                            reporter_id=reporter_name,
                            latitude=sos_lat,
                            longitude=sos_lon,
                            location_node_id=None if active_gps_tuple else sos_node_id,
                            description=sos_desc,
                            people_affected=10,
                        ),
                        client,
                    )
                    st.rerun()
            with sos_btn_cols[1]:
                if st.button(
                    "Run watchdog check",
                    icon=":material/timer_off:",
                    width="stretch",
                    key="btn_run_watchdog",
                ):
                    _run_action(client.run_watchdog, client)
                    st.rerun()

with tab_logs:
    if briefing := state.get("last_briefing"):
        st.info(
            f"**Status:** `{briefing['cycle_status']}` — {briefing['executive_summary']}",
            title="Latest coordinator briefing",
            icon=":material/psychology:",
        )
    trace = state.get("negotiation_trace", [])
    role_filter = st.pills(
        "Filter agent trace by role",
        options=["coordinator", "triage", "hazard_monitor", "inventory", "routing", "system"],
        selection_mode="multi",
        default=["coordinator", "triage", "hazard_monitor", "inventory", "routing", "system"],
        key="log_role_filter",
    )
    allowed_roles = set(role_filter) if role_filter else set()
    filtered_trace = [entry for entry in reversed(trace) if entry["agent_role"] in allowed_roles]

    if not filtered_trace:
        st.info("No log entries match the selected role filters.")
    else:
        log_rows = [
            {
                "Timestamp": e["timestamp"],
                "Agent": e["agent_name"],
                "Role": e["agent_role"].upper(),
                "Level": e["level"].upper(),
                "Action": e["action"],
                "Summary": e["summary"],
            }
            for e in filtered_trace[:50]
        ]
        st.dataframe(
            pd.DataFrame(log_rows),
            width="stretch",
            hide_index=True,
            alt="Real-time multi-agent activity and negotiation trace log.",
        )
