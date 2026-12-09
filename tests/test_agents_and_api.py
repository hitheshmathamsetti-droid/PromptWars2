"""End-to-end tests for AI agents and FastAPI endpoints with mocked Gemini calls."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.agents.base import DEFAULT_GEMINI_MODEL, GeminiAgentClient
from app.api.main import create_app
from app.api.state import PlatformStore, SlidingWindowRateLimiter

HQ_HEADERS = {"X-Role": "HQ_COMMANDER", "X-Role-Secret": "dev-secret"}
RESPONDER_HEADERS = {"X-Role": "FIELD_RESPONDER", "X-Role-Secret": "dev-secret"}
SUPPLIER_HEADERS = {"X-Role": "SUPPLIER", "X-Role-Secret": "dev-secret"}


class _SchemaAwareMockInteractions:
    """Mock google-genai client.interactions.create returning valid schema-conformant JSON offline."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def create(
        self,
        model: str,
        input: str,
        system_instruction: str,
        generation_config: dict,
        response_format: dict | None = None,
        **kwargs: object,
    ) -> object:
        self.calls.append(model)
        title = (response_format or {}).get("title", "")

        if title == "WeatherLLMOutput":
            payload = {
                "zone_id": "camp-river",
                "danger_rate": 84.0,
                "severity": "HIGH_DANGER",
                "blocked_roads": ["seg-hube-campr"],
                "reason": "Mocked Gemini weather intelligence assessment.",
            }
        elif title == "InventoryLLMOutput":
            payload = {
                "camp_id": "camp-river",
                "hours_remaining": 6.0,
                "priority_score": 88,
                "allocations": [{"supplier_id": "hub-east", "item": "water", "qty": 500}],
                "shortage_alert": False,
            }
        elif title == "RoutingLLMOutput":
            payload = {
                "selected_route_id": "ord-1:hub-east->camp-river",
                "rerouted": False,
                "vehicle_type": "4x4_high_clearance",
                "estimated_eta_min": 6.5,
                "justification": "Mocked Gemini safest viable route selection.",
            }
        elif title == "SafetyLLMOutput":
            payload = {
                "hq_alert_pin": "37.7850,-122.4080 [CRITICAL] sos-1",
                "block_zone_id": "haz-block-sos-1",
                "nearest_rescue_team_id": "team-bravo",
                "rescue_vehicle_type": "4x4_high_clearance",
                "reassign_order_id": "ord-seed-echo",
                "compact_sos_packet": "SOS|sos-1|37.7850,-122.4080|CRITICAL|BLK",
            }
        elif title == "CoordinatorLLMOutput":
            payload = {
                "decision_summary": "Mocked Gemini coordinator briefing.",
                "requires_human_approval": False,
                "status": "AUTO_DISPATCHED",
                "agent_negotiation_log": [
                    "WeatherAgent flagged high-danger coastal zones.",
                    "InventoryAgent matched ready hubs first.",
                    "RoutingAgent assigned safest corridor.",
                ],
                "assistant_reply": "All agents aligned on relief plan.",
            }
        elif title == "AssistantActionPlan":
            lower = input.lower()
            if "simulate" in lower and "flash flood" in lower:
                payload = {
                    "action": "simulate_event",
                    "sim_event": "flash_flood",
                    "rationale": "Mocked Gemini translated flash flood simulation.",
                }
            else:
                payload = {
                    "action": "query_status",
                    "rationale": "Mocked Gemini status query.",
                }
        else:
            payload = {}

        return SimpleNamespace(output_text=json.dumps(payload))


class _MockGenAIClient:
    def __init__(self) -> None:
        self.interactions = _SchemaAwareMockInteractions()


def _make_mocked_client(max_requests: int = 25) -> tuple[TestClient, PlatformStore, _MockGenAIClient]:
    mock_sdk = _MockGenAIClient()
    llm_client = GeminiAgentClient(
        model=DEFAULT_GEMINI_MODEL,
        api_key="mocked-offline-key",
        client=mock_sdk,  # type: ignore[arg-type]
    )
    store = PlatformStore(llm_client=llm_client)
    limiter = SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=60)
    app = create_app(store=store, rate_limiter=limiter)
    return TestClient(app), store, mock_sdk


def test_sos_watchdog_auto_reassignment_via_api() -> None:
    client, store, _ = _make_mocked_client()

    # Backdate team-echo's telemetry so the watchdog flags it as stalled/unresponsive
    with store._lock:
        echo = next(t for t in store.teams if t.id == "team-echo")
        echo.status = "en_route"
        echo.assigned_order_id = "ord-seed-echo"
        echo.updated_at = datetime.now(timezone.utc) - timedelta(minutes=30)

    res = client.post(
        "/sos/watchdog",
        headers=RESPONDER_HEADERS,
        json={"stall_timeout_minutes": 15.0},
    )
    assert res.status_code == 200
    body = res.json()
    assert "team-echo" in body["stalled_team_ids"]
    assert len(body["hq_pins"]) >= 1
    assert "ord-seed-echo" in body["decision"]["reassigned_order_ids"]

    state = client.get("/state", headers=HQ_HEADERS).json()
    reassigned_order = next(o for o in state["orders"] if o["id"] == "ord-seed-echo")
    assert reassigned_order["assigned_team_id"] != "team-echo"
    assert reassigned_order["assigned_team_id"] is not None


def test_hitl_approval_pause_on_high_danger_over_75() -> None:
    client, _, mock_sdk = _make_mocked_client()

    # Create a critical SOS near camp-river (pushes destination danger_rate = 100 > 75)
    sos_res = client.post(
        "/sos/trigger",
        headers=RESPONDER_HEADERS,
        json={
            "reporter_id": "unit-river",
            "gps": {"latitude": 37.7850, "longitude": -122.4080},
            "location_node_id": "camp-river",
            "severity": "critical",
            "description": "Levee breach inside camp-river",
            "people_affected": 40,
            "run_watchdog": False,
        },
    )
    assert sos_res.status_code == 200

    cycle_res = client.post("/dispatch/cycle", headers=HQ_HEADERS)
    assert cycle_res.status_code == 200
    pending_ids = cycle_res.json()["hitl_pending_order_ids"]
    assert len(pending_ids) >= 1
    assert DEFAULT_GEMINI_MODEL in mock_sdk.interactions.calls

    # Held orders remain pending until HQ explicitly approves
    state = client.get("/state", headers=HQ_HEADERS).json()
    held_order = next(o for o in state["orders"] if o["id"] == pending_ids[0])
    assert held_order["status"] == "pending"

    approve = client.post(
        f"/hitl/{pending_ids[0]}/approve",
        headers=HQ_HEADERS,
        json={"approver_id": "hq-lead", "reason": "Airspace cleared"},
    )
    assert approve.status_code == 200
    assert approve.json()["order"]["status"] == "dispatched"


def test_offline_packet_queuing_and_sync_on_reconnect() -> None:
    client, _, _ = _make_mocked_client()

    # Degrade INTERNET -> BLE_MESH_QUEUE -> FM_BROADCAST_RECEIVE_ONLY
    assert (
        client.post("/comms/mode", headers=HQ_HEADERS, json={"mode": "BLE_MESH_QUEUE"}).status_code
        == 200
    )
    client.post(
        "/sos/trigger",
        headers=RESPONDER_HEADERS,
        json={
            "reporter_id": "ble-node-1",
            "gps": {"latitude": 37.7620, "longitude": -122.4150},
            "severity": "critical",
            "description": "BLE queued distress packet",
            "run_watchdog": False,
        },
    )

    assert (
        client.post(
            "/comms/mode",
            headers=HQ_HEADERS,
            json={"mode": "FM_BROADCAST_RECEIVE_ONLY"},
        ).status_code
        == 200
    )
    client.post(
        "/reports/field",
        headers=RESPONDER_HEADERS,
        json={"reporter_id": "fm-node-2", "status": "Blocked", "segment_id": "seg-whp-camph"},
    )

    status_before = client.get("/comms/status", headers=SUPPLIER_HEADERS).json()
    assert status_before["comms_mode"] == "FM_BROADCAST_RECEIVE_ONLY"
    assert status_before["unsynced_count"] >= 2

    # Restoring INTERNET syncs all queued packets
    restore = client.post("/comms/mode", headers=HQ_HEADERS, json={"mode": "INTERNET"}).json()
    assert restore["comms_mode"] == "INTERNET"
    assert restore["synced_packets"] >= 2
    assert restore["pending_unsynced"] == 0


def test_role_based_access_rejection() -> None:
    client, _, _ = _make_mocked_client()

    # Missing/wrong auth headers -> 401
    assert client.get("/state").status_code == 401
    assert (
        client.get(
            "/state", headers={"X-Role": "HQ_COMMANDER", "X-Role-Secret": "bad-secret"}
        ).status_code
        == 401
    )

    # Unknown role -> 403
    assert (
        client.get(
            "/state", headers={"X-Role": "GUEST", "X-Role-Secret": "dev-secret"}
        ).status_code
        == 403
    )

    # FIELD_RESPONDER rejected from HQ_COMMANDER endpoints
    assert client.post("/dispatch/cycle", headers=RESPONDER_HEADERS).status_code == 403
    assert client.post("/simulate/flash_flood", headers=RESPONDER_HEADERS).status_code == 403
    assert (
        client.post(
            "/hitl/ord-seed-echo/approve",
            headers=RESPONDER_HEADERS,
            json={"approver_id": "resp-1"},
        ).status_code
        == 403
    )

    # SUPPLIER rejected from field/SOS and dispatch endpoints
    assert (
        client.post(
            "/sos/trigger",
            headers=SUPPLIER_HEADERS,
            json={
                "reporter_id": "sup-1",
                "gps": {"latitude": 37.77, "longitude": -122.42},
                "description": "Test",
            },
        ).status_code
        == 403
    )
    assert client.post("/dispatch/cycle", headers=SUPPLIER_HEADERS).status_code == 403


def test_simulated_disaster_events_and_mocked_assistant() -> None:
    client, _, mock_sdk = _make_mocked_client()

    for event in ("flash_flood", "camp_surge", "vehicle_sos", "network_outage"):
        res = client.post(f"/simulate/{event}", headers=HQ_HEADERS)
        assert res.status_code == 200
        assert res.json()["event_type"] == event

    # Mocked Gemini AI Assistant translates NL command without network access
    ai_res = client.post(
        "/assistant/command",
        headers=HQ_HEADERS,
        json={"command": "Simulate flash flood now"},
    )
    assert ai_res.status_code == 200
    assert ai_res.json()["used_fallback"] is False
    assert ai_res.json()["action_plan"]["action"] == "simulate_event"
    assert DEFAULT_GEMINI_MODEL in mock_sdk.interactions.calls
