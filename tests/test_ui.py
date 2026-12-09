"""Unit and headless UI tests for the Streamlit + Folium Command Center."""

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.agents.base import GeminiAgentClient
from app.api.state import PlatformStore
from app.ui.api_client import BackendAPIError, CommandCenterAPIClient
from app.ui.map_builder import ALL_MAP_LAYERS, build_command_map, format_danger_badge


def test_format_danger_badge_non_color_labels() -> None:
    assert format_danger_badge(85.0) == "HIGH 85%"
    assert format_danger_badge(50.0) == "MED 50%"
    assert format_danger_badge(12.0) == "SAFE 12%"
    assert format_danger_badge(100.0, is_blocked=True) == "BLOCKED 100%"
    assert format_danger_badge(72.0, is_flooded=True) == "FLOODED 72%"


def test_folium_map_contains_accessible_layers_badges_and_patterns() -> None:
    store = PlatformStore(llm_client=GeminiAgentClient(api_key=""))
    store.simulate_event("flash_flood")
    state = store.snapshot().model_dump(mode="json")

    fmap = build_command_map(state, enabled_layers=set(ALL_MAP_LAYERS))
    html = fmap.get_root().render()

    assert "Warehouses [WH]" in html
    assert "Ready Hubs [HUB]" in html
    assert "Camps [CAMP]" in html
    assert "Evacuation Sites [EVAC]" in html
    assert "Delivery Points [DROP]" in html
    assert "Rescue Teams (GPS)" in html
    assert "Past Danger Zones (Dashed)" in html
    assert "Active Danger Zones (Solid)" in html
    assert "Safe \\u0026 Rerouted Paths" in html or "Safe & Rerouted Paths" in html

    # Verify non-color badges and dashed/solid pattern encodings are emitted
    assert "ACTIVE" in html
    assert "PAST" in html
    assert "HIGH" in html or "FLOODED" in html
    assert "dashArray" in html


def test_folium_map_plots_live_responder_gps() -> None:
    store = PlatformStore(llm_client=GeminiAgentClient(api_key=""))
    state = store.snapshot().model_dump(mode="json")

    fmap = build_command_map(
        state,
        enabled_layers=set(ALL_MAP_LAYERS),
        responder_gps={"latitude": 37.7799, "longitude": -122.4144, "accuracy_m": 25},
    )
    html = fmap.get_root().render()
    assert "My Live GPS [RESPONDER]" in html
    assert "37.77990, -122.41440" in html


def test_api_client_headers_and_error_handling() -> None:
    client = CommandCenterAPIClient(
        base_url="http://127.0.0.1:8000",
        role="FIELD_RESPONDER",
        role_secret="dev-secret",
    )
    headers = client._headers()
    assert headers["X-Role"] == "FIELD_RESPONDER"
    assert headers["X-Role-Secret"] == "dev-secret"

    with patch("app.ui.api_client.requests.request") as mock_req:
        mock_req.return_value.status_code = 429
        mock_req.return_value.json.return_value = {"detail": "Rate limit exceeded"}
        try:
            client.run_dispatch_cycle()
            raise AssertionError("Expected BackendAPIError")
        except BackendAPIError as exc:
            assert exc.status_code == 429
            assert "Rate limit exceeded" in exc.detail


def test_streamlit_dashboard_renders_with_apptest() -> None:
    store = PlatformStore(llm_client=GeminiAgentClient(api_key=""))
    store.run_dispatch_cycle()
    state_json = store.snapshot().model_dump(mode="json")
    dashboard_path = Path(__file__).resolve().parents[1] / "app" / "ui" / "dashboard.py"

    with patch("app.ui.api_client.CommandCenterAPIClient.get_state", return_value=state_json):
        at = AppTest.from_file(dashboard_path, default_timeout=15)
        at.run()
        assert not at.exception
        assert len(at.title) == 1
        assert "command center" in at.title[0].value.lower()
        assert len(at.metric) >= 4


def test_streamlit_hitl_approval_and_ai_assistant_sidebar() -> None:
    store = PlatformStore(llm_client=GeminiAgentClient(api_key=""))
    # Trigger a high-danger SOS at camp-river so a HITL hold appears
    store.simulate_event("flash_flood")
    state_json = store.snapshot().model_dump(mode="json")
    dashboard_path = Path(__file__).resolve().parents[1] / "app" / "ui" / "dashboard.py"

    assistant_reply = {
        "action_plan": {"action": "query_status", "rationale": "Status requested"},
        "executed": True,
        "message": "Status: INTERNET mode, 3 camps tracked.",
        "used_fallback": True,
        "result": {},
        "log_entry": {},
    }

    with (
        patch("app.ui.api_client.CommandCenterAPIClient.get_state", return_value=state_json),
        patch(
            "app.ui.api_client.CommandCenterAPIClient.send_assistant_command",
            return_value=assistant_reply,
        ) as mock_assist,
    ):
        at = AppTest.from_file(dashboard_path, default_timeout=15)
        at.run()
        assert not at.exception

        # Submit a natural-language command in the AI Assistant sidebar
        assert len(at.chat_input) == 1
        at.chat_input[0].set_value("What is the current status?").run()
        assert not at.exception
        mock_assist.assert_called_once_with("What is the current status?")
        assert len(at.chat_message) >= 2


def test_streamlit_live_gps_and_vehicle_movement_toggles() -> None:
    store = PlatformStore(llm_client=GeminiAgentClient(api_key=""))
    store.run_dispatch_cycle()
    state_json = store.snapshot().model_dump(mode="json")
    dashboard_path = Path(__file__).resolve().parents[1] / "app" / "ui" / "dashboard.py"

    with (
        patch("app.ui.api_client.CommandCenterAPIClient.get_state", return_value=state_json),
        patch(
            "app.ui.api_client.CommandCenterAPIClient.tick_vehicle_movement",
            return_value={"advanced_teams": ["team-alpha"], "delivered_orders": []},
        ) as mock_tick,
    ):
        at = AppTest.from_file(dashboard_path, default_timeout=15)
        at.run()
        assert not at.exception
        assert len(at.toggle) >= 2

        # Enable Live Vehicle Movement toggle -> invokes tick_vehicle_movement inside fragment
        at.toggle(key="live_vehicle_movement").set_value(True).run()
        assert not at.exception
        assert mock_tick.called

        # Enable Use My Live GPS toggle -> mounts CCv2 component cleanly
        at.toggle(key="use_live_gps").set_value(True).run()
        assert not at.exception
