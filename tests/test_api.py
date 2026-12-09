"""Integration tests for FastAPI backend, simulator, comms modes, auth, and rate limiting."""

from fastapi.testclient import TestClient

from app.agents.base import GeminiAgentClient
from app.api.main import create_app
from app.api.state import PlatformStore, SlidingWindowRateLimiter
from app.data.seed_scenario import create_seed_scenario

HQ_HEADERS = {"X-Role": "HQ_COMMANDER", "X-Role-Secret": "dev-secret"}
RESPONDER_HEADERS = {"X-Role": "FIELD_RESPONDER", "X-Role-Secret": "dev-secret"}
SUPPLIER_HEADERS = {"X-Role": "SUPPLIER", "X-Role-Secret": "dev-secret"}


def _make_test_client(max_requests: int = 20) -> TestClient:
    store = PlatformStore(llm_client=GeminiAgentClient(api_key=""))
    limiter = SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=60)
    app = create_app(store=store, rate_limiter=limiter)
    return TestClient(app)


def test_seed_scenario_completeness() -> None:
    seed = create_seed_scenario()
    node_types = {n.node_type for n in seed.nodes}
    assert {"warehouse", "ready_hub", "camp", "evacuation_site", "delivery_point"} <= node_types
    assert any(h.status == "historical" for h in seed.hazards)
    assert any(h.status == "active" for h in seed.hazards)
    assert len(seed.teams) >= 4
    assert len(seed.camps) >= 3
    assert all(c.rescued_headcount > 0 for c in seed.camps)


def test_role_based_headers_and_permissions() -> None:
    client = _make_test_client()

    # Missing role / bad secret -> 401; invalid role -> 403
    assert client.get("/state").status_code == 401
    assert client.get("/state", headers={"X-Role": "HQ_COMMANDER", "X-Role-Secret": "wrong"}).status_code == 401
    assert client.get("/state", headers={"X-Role": "HACKER", "X-Role-Secret": "dev-secret"}).status_code == 403

    # Responder can read state and submit field reports, but cannot run HQ dispatch cycle
    assert client.get("/state", headers=RESPONDER_HEADERS).status_code == 200
    assert client.post("/dispatch/cycle", headers=RESPONDER_HEADERS).status_code == 403

    # Supplier can restock inventory, but cannot submit SOS or field reports
    restock_res = client.post(
        "/inventory/restock",
        headers=SUPPLIER_HEADERS,
        json={
            "id": "inv-sup-water",
            "name": "Reserve Water",
            "category": "water",
            "quantity": 200,
            "unit": "liters",
            "ready_to_deliver": True,
            "cold_chain": False,
            "urgency": "high",
            "location_node_id": "wh-central",
        },
    )
    assert restock_res.status_code == 200
    assert (
        client.post(
            "/reports/field",
            headers=SUPPLIER_HEADERS,
            json={"reporter_id": "sup-1", "status": "Safe", "segment_id": "seg-whc-hubn"},
        ).status_code
        == 403
    )


def test_dispatch_cycle_field_reports_sos_and_hitl_flow() -> None:
    client = _make_test_client()

    # Initial dispatch cycle
    cycle_res = client.post("/dispatch/cycle", headers=HQ_HEADERS)
    assert cycle_res.status_code == 200
    assert cycle_res.json()["orders_count"] >= 1

    # 2-tap field report marks coastal segment Flooded
    rep_res = client.post(
        "/reports/field",
        headers=RESPONDER_HEADERS,
        json={
            "reporter_id": "responder-7",
            "status": "Flooded",
            "segment_id": "seg-hube-campr",
        },
    )
    assert rep_res.status_code == 200
    assert rep_res.json()["network_risk"]["segment_risks"]["seg-hube-campr"]["is_flooded"] is True

    # Manual 1-tap SOS trigger near camp-river (pushes zone danger_rate to 100 -> HITL gate on next cycle!)
    sos_res = client.post(
        "/sos/trigger",
        headers=RESPONDER_HEADERS,
        json={
            "reporter_id": "medic-9",
            "gps": {"latitude": 37.7850, "longitude": -122.4080},
            "location_node_id": "camp-river",
            "severity": "critical",
            "description": "Levee breach flooding camp access road",
            "people_affected": 35,
            "run_watchdog": True,
        },
    )
    assert sos_res.status_code == 200
    assert len(sos_res.json()["hq_pins"]) >= 1

    # Run cycle after SOS -> high-danger orders into camp-river held for HITL approval
    cycle_2 = client.post("/dispatch/cycle", headers=HQ_HEADERS)
    assert cycle_2.status_code == 200
    pending_ids = cycle_2.json()["hitl_pending_order_ids"]
    assert len(pending_ids) >= 1

    # Approve first HITL order, reject second (if present) or test reject on a second cycle
    first_id = pending_ids[0]
    approve_res = client.post(
        f"/hitl/{first_id}/approve",
        headers=HQ_HEADERS,
        json={"approver_id": "cmd-01", "reason": "Drone corridor cleared"},
    )
    assert approve_res.status_code == 200
    assert approve_res.json()["order"]["status"] == "dispatched"
    assert first_id not in approve_res.json()["hitl_pending_order_ids"]

    if len(pending_ids) > 1:
        second_id = pending_ids[1]
        reject_res = client.post(
            f"/hitl/{second_id}/reject",
            headers=HQ_HEADERS,
            json={"approver_id": "cmd-01", "reason": "Bridge collapsed"},
        )
        assert reject_res.status_code == 200
        assert reject_res.json()["order"]["status"] == "cancelled"


def test_live_disaster_simulator_all_four_events() -> None:
    client = _make_test_client()

    for event in ("flash_flood", "camp_surge", "vehicle_sos", "network_outage"):
        res = client.post(f"/simulate/{event}", headers=HQ_HEADERS)
        assert res.status_code == 200, f"Failed for {event}: {res.text}"
        body = res.json()
        assert body["event_type"] == event

    state = client.get("/state", headers=HQ_HEADERS).json()
    assert state["comms_mode"] == "BLE_MESH_QUEUE"
    assert len(state["hq_pins"]) >= 1
    assert len(state["negotiation_trace"]) >= 5


def test_offline_first_comms_queue_and_sync_on_restore() -> None:
    client = _make_test_client()

    # Transition INTERNET -> BLE_MESH_QUEUE -> FM_BROADCAST_RECEIVE_ONLY
    r1 = client.post("/comms/mode", headers=HQ_HEADERS, json={"mode": "BLE_MESH_QUEUE"})
    assert r1.status_code == 200
    assert r1.json()["comms_mode"] == "BLE_MESH_QUEUE"

    # Trigger SOS and 2-tap report while offline -> queued locally as compact packets
    client.post(
        "/sos/trigger",
        headers=RESPONDER_HEADERS,
        json={
            "reporter_id": "scout-ble",
            "gps": {"latitude": 37.7550, "longitude": -122.4420},
            "severity": "critical",
            "description": "Offline BLE SOS beacon",
        },
    )
    client.post("/comms/mode", headers=HQ_HEADERS, json={"mode": "FM_BROADCAST_RECEIVE_ONLY"})
    client.post(
        "/reports/field",
        headers=RESPONDER_HEADERS,
        json={"reporter_id": "scout-fm", "status": "Blocked", "segment_id": "seg-whp-camph"},
    )

    comms_status = client.get("/comms/status", headers=RESPONDER_HEADERS).json()
    assert comms_status["comms_mode"] == "FM_BROADCAST_RECEIVE_ONLY"
    assert comms_status["unsynced_count"] >= 2

    # Restore INTERNET -> automatically syncs queued packets
    restore = client.post("/comms/mode", headers=HQ_HEADERS, json={"mode": "INTERNET"})
    assert restore.status_code == 200
    assert restore.json()["synced_packets"] >= 2
    assert restore.json()["pending_unsynced"] == 0


def test_ai_assistant_translates_natural_language_and_enforces_roles() -> None:
    client = _make_test_client()

    # HQ executes natural language simulation & field report
    sim_cmd = client.post(
        "/assistant/command",
        headers=HQ_HEADERS,
        json={"command": "Simulate flash flood and trigger response"},
    )
    assert sim_cmd.status_code == 200
    assert sim_cmd.json()["action_plan"]["action"] == "simulate_event"
    assert sim_cmd.json()["action_plan"]["sim_event"] == "flash_flood"
    assert sim_cmd.json()["executed"] is True

    rep_cmd = client.post(
        "/assistant/command",
        headers=RESPONDER_HEADERS,
        json={"command": "Mark road seg-whc-hubn blocked immediately"},
    )
    assert rep_cmd.status_code == 200
    assert rep_cmd.json()["action_plan"]["action"] == "submit_field_report"
    assert rep_cmd.json()["action_plan"]["report_status"] == "Blocked"

    # Responder cannot run HQ-only dispatch via AI assistant
    forbidden = client.post(
        "/assistant/command",
        headers=RESPONDER_HEADERS,
        json={"command": "Run autonomous dispatch cycle now"},
    )
    assert forbidden.status_code == 403


def test_rate_limiting_on_sos_and_dispatch_endpoints() -> None:
    client = _make_test_client(max_requests=2)

    for _ in range(2):
        ok = client.post("/dispatch/cycle", headers=HQ_HEADERS)
        assert ok.status_code == 200

    limited = client.post("/dispatch/cycle", headers=HQ_HEADERS)
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers


def test_live_vehicle_movement_tick_advances_and_delivers() -> None:
    client = _make_test_client()
    client.post("/dispatch/cycle", headers=HQ_HEADERS)

    before_state = client.get("/state", headers=HQ_HEADERS).json()
    moving_orders = [o for o in before_state["orders"] if o["status"] == "dispatched" and o["assigned_team_id"]]
    assert len(moving_orders) >= 1

    # 4 ticks of 0.25 advance vehicles to 100% and mark orders delivered
    delivered_total: list[str] = []
    for _ in range(4):
        res = client.post(
            "/vehicles/tick",
            headers=RESPONDER_HEADERS,
            json={"step_fraction": 0.25},
        )
        assert res.status_code == 200
        delivered_total.extend(res.json()["delivered_orders"])

    assert len(delivered_total) >= 1
    after_state = client.get("/state", headers=HQ_HEADERS).json()
    for oid in delivered_total:
        order = next(o for o in after_state["orders"] if o["id"] == oid)
        assert order["status"] == "delivered"
