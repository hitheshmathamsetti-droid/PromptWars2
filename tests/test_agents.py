"""Unit tests for the 5 specialized AI agents and Gemini structured/fallback client."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.agents.base import DEFAULT_GEMINI_MODEL, GeminiAgentClient
from app.agents.coordinator_agent import CoordinatorAgent
from app.agents.inventory_agent import InventoryAgent
from app.agents.routing_agent import RoutingAgent
from app.agents.safety_agent import SafetyAgent
from app.agents.weather_agent import WeatherAgent, WeatherLLMOutput
from app.engines.demand_engine import CampDemandInput
from app.engines.risk_engine import FieldReport, RoadSegment, WeatherCondition
from app.models.schemas import (
    GPSCoordinate,
    HazardZone,
    LocationNode,
    ReliefOrder,
    RescueTeam,
    SOSAlert,
    SupplyItem,
)


class _MockInteractionsAPI:
    def __init__(self, output_text: str | None = None, raise_exc: Exception | None = None) -> None:
        self._output_text = output_text
        self._raise_exc = raise_exc
        self.called_model: str | None = None
        self.called_generation_config: dict | None = None

    def create(
        self,
        model: str,
        input: str,
        system_instruction: str,
        generation_config: dict,
        **kwargs: object,
    ) -> object:
        self.called_model = model
        self.called_generation_config = generation_config
        if self._raise_exc is not None:
            raise self._raise_exc
        return SimpleNamespace(output_text=self._output_text)


class _MockGenAIClient:
    def __init__(self, output_text: str | None = None, raise_exc: Exception | None = None) -> None:
        self.interactions = _MockInteractionsAPI(output_text=output_text, raise_exc=raise_exc)


def _network_fixture() -> tuple[list[LocationNode], list[RoadSegment]]:
    nodes = [
        LocationNode(
            id="hub-1",
            name="Alpha Ready Hub",
            node_type="ready_hub",
            gps=GPSCoordinate(latitude=37.7700, longitude=-122.4200),
        ),
        LocationNode(
            id="wh-1",
            name="Regional Warehouse",
            node_type="warehouse",
            gps=GPSCoordinate(latitude=37.7600, longitude=-122.4300),
        ),
        LocationNode(
            id="hub-mid",
            name="Midway Junction",
            node_type="ready_hub",
            gps=GPSCoordinate(latitude=37.7820, longitude=-122.4050),
        ),
        LocationNode(
            id="hub-alt",
            name="Highland Bypass",
            node_type="ready_hub",
            gps=GPSCoordinate(latitude=37.7520, longitude=-122.4050),
        ),
        LocationNode(
            id="camp-1",
            name="Riverbend Camp",
            node_type="camp",
            gps=GPSCoordinate(latitude=37.7700, longitude=-122.3900),
        ),
    ]
    by_id = {n.id: n for n in nodes}
    segments = [
        RoadSegment(
            id="seg-hub-mid",
            from_node_id="hub-1",
            to_node_id="hub-mid",
            start_gps=by_id["hub-1"].gps,
            end_gps=by_id["hub-mid"].gps,
            distance_km=2.0,
            base_speed_kmh=60.0,
            terrain="paved",
        ),
        RoadSegment(
            id="seg-mid-camp",
            from_node_id="hub-mid",
            to_node_id="camp-1",
            start_gps=by_id["hub-mid"].gps,
            end_gps=by_id["camp-1"].gps,
            distance_km=2.0,
            base_speed_kmh=60.0,
            terrain="paved",
        ),
        RoadSegment(
            id="seg-hub-alt",
            from_node_id="hub-1",
            to_node_id="hub-alt",
            start_gps=by_id["hub-1"].gps,
            end_gps=by_id["hub-alt"].gps,
            distance_km=3.0,
            base_speed_kmh=45.0,
            terrain="unpaved",
        ),
        RoadSegment(
            id="seg-alt-camp",
            from_node_id="hub-alt",
            to_node_id="camp-1",
            start_gps=by_id["hub-alt"].gps,
            end_gps=by_id["camp-1"].gps,
            distance_km=3.0,
            base_speed_kmh=45.0,
            terrain="mountain",
        ),
        RoadSegment(
            id="seg-wh-hub",
            from_node_id="wh-1",
            to_node_id="hub-1",
            start_gps=by_id["wh-1"].gps,
            end_gps=by_id["hub-1"].gps,
            distance_km=1.8,
            base_speed_kmh=55.0,
            terrain="paved",
        ),
    ]
    return nodes, segments


def test_gemini_client_structured_output_and_rate_limit_fallback() -> None:
    # 1. Placeholder key -> deterministic fallback
    unconfigured = GeminiAgentClient(api_key="your_key_here")
    assert unconfigured.is_llm_available is False

    # 2. Mocked Gemini structured JSON response using models/gemini-3.8-flash + Interactions API
    valid_json = WeatherLLMOutput(
        zone_id="camp-1",
        danger_rate=82.0,
        severity="HIGH_DANGER",
        blocked_roads=["seg-hub-mid"],
        reason="Storm surge flooding northern corridor.",
    ).model_dump_json()
    mock_client = _MockGenAIClient(output_text=valid_json)
    configured = GeminiAgentClient(api_key="test-key", client=mock_client)  # type: ignore[arg-type]
    res, used_fallback, reason = configured.generate_structured(
        prompt="test",
        system_instruction="test",
        response_schema=WeatherLLMOutput,
        fallback_fn=lambda: WeatherLLMOutput(
            zone_id="camp-1",
            danger_rate=10.0,
            severity="SAFE",
            blocked_roads=[],
            reason="fallback",
        ),
    )
    assert mock_client.interactions.called_model == DEFAULT_GEMINI_MODEL
    assert mock_client.interactions.called_generation_config == {
        "max_output_tokens": 65536,
        "thinking_level": "medium",
    }
    assert used_fallback is False
    assert reason is None
    assert res.severity == "HIGH_DANGER"

    # 3. Simulated rate-limit/network exception -> deterministic fallback
    failing_client = _MockGenAIClient(raise_exc=RuntimeError("429 RESOURCE_EXHAUSTED"))
    rate_limited = GeminiAgentClient(api_key="test-key", client=failing_client)  # type: ignore[arg-type]
    fb_res, fb_used, fb_reason = rate_limited.generate_structured(
        prompt="test",
        system_instruction="test",
        response_schema=WeatherLLMOutput,
        fallback_fn=lambda: WeatherLLMOutput(
            zone_id="camp-1",
            danger_rate=50.0,
            severity="CAUTION",
            blocked_roads=[],
            reason="fallback-active",
        ),
    )
    assert fb_used is True
    assert "429" in (fb_reason or "")
    assert fb_res.reason == "fallback-active"


def test_weather_agent_flags_high_danger_zones_and_segments() -> None:
    nodes, segments = _network_fixture()
    agent = WeatherAgent(llm_client=GeminiAgentClient(api_key=""))
    storm = WeatherCondition(severity=72.0, precipitation_mm_hr=35.0, wind_speed_kmh=70.0)
    hazard = HazardZone(
        id="haz-flood",
        name="North Bridge Flood",
        status="active",
        danger_rate=88.0,
        center=nodes[2].gps,
        radius_km=2.0,
    )
    flood_report = FieldReport(
        id="rep-f1",
        reporter_id="scout-1",
        status="Flooded",
        segment_id="seg-hub-mid",
    )

    result = agent.run(storm, [hazard], segments, nodes, [flood_report], high_danger_threshold=65.0)
    assert result.used_fallback is True
    assert "hub-mid" in result.decision.flagged_zone_ids
    assert "seg-hub-mid" in result.decision.flagged_segment_ids
    assert result.log_entry.agent_role == "hazard_monitor"


def test_inventory_agent_supports_partial_split_fulfillment() -> None:
    nodes, _ = _network_fixture()
    agent = InventoryAgent(llm_client=GeminiAgentClient(api_key=""))

    camps = [
        CampDemandInput(
            camp_id="camp-1",
            camp_name="Riverbend Camp",
            rescued_headcount=100,  # needs 300 L water, 200 food, 15 medical
            current_water_liters=0.0,
            current_food_packs=200.0,
            current_medical_kits=15.0,
            danger_rate=40.0,
        )
    ]
    # Water split across hub-1 (120 L) and wh-1 (250 L)
    inventory = [
        SupplyItem(
            id="w-hub",
            name="Bottled Water (Hub)",
            category="water",
            quantity=120,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="high",
            location_node_id="hub-1",
        ),
        SupplyItem(
            id="w-wh",
            name="Bulk Water (Warehouse)",
            category="water",
            quantity=250,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="high",
            location_node_id="wh-1",
        ),
    ]

    result = agent.run(camps, nodes, inventory)
    assert result.fulfillments[0].fully_fulfilled is True
    assert result.fulfillments[0].split_across_suppliers is True
    assert len(result.relief_orders) == 2
    total_allocated = sum(o.items[0].quantity for o in result.relief_orders)
    assert total_allocated == 300
    assert {o.origin_node_id for o in result.relief_orders} == {"hub-1", "wh-1"}


def test_routing_agent_assigns_vehicles_and_reroutes() -> None:
    nodes, segments = _network_fixture()
    weather_agent = WeatherAgent(llm_client=GeminiAgentClient(api_key=""))
    routing_agent = RoutingAgent(llm_client=GeminiAgentClient(api_key=""))

    calm = WeatherCondition(severity=5.0)
    base_risks = weather_agent.run(calm, [], segments, nodes).network_risk.segment_risks

    order = ReliefOrder(
        id="ord-1",
        origin_node_id="hub-1",
        destination_node_id="camp-1",
        items=[
            SupplyItem(
                id="sup-1",
                name="Water",
                category="water",
                quantity=50,
                ready_to_deliver=True,
                cold_chain=False,
                urgency="high",
            )
        ],
    )
    teams = [
        RescueTeam(
            id="team-truck",
            name="Truck 1",
            gps=nodes[0].gps,
            status="available",
            vehicle_type="standard_truck",
            capacity_kg=1000.0,
        ),
        RescueTeam(
            id="team-4x4",
            name="Rover 4x4",
            gps=nodes[0].gps,
            status="available",
            vehicle_type="4x4_high_clearance",
            capacity_kg=800.0,
        ),
    ]

    first = routing_agent.run([order], teams, nodes, segments, base_risks)
    assert first.dispatch_plans[0].route.node_path == ["hub-1", "hub-mid", "camp-1"]
    assert first.dispatch_plans[0].recommended_vehicle == "standard_truck"
    assert first.dispatch_plans[0].assigned_team_id == "team-truck"

    # Block north path -> dynamic rerouting onto south mountain corridor
    blocked = FieldReport(
        id="rep-blk",
        reporter_id="unit-9",
        status="Blocked",
        segment_id="seg-hub-mid",
    )
    new_risks = weather_agent.run(calm, [], segments, nodes, [blocked]).network_risk.segment_risks
    second = routing_agent.run(
        first.updated_orders,
        first.updated_teams,
        nodes,
        segments,
        new_risks,
        active_routes=first.active_routes,
    )
    assert second.dispatch_plans[0].rerouted is True
    assert second.dispatch_plans[0].route.node_path == ["hub-1", "hub-alt", "camp-1"]
    assert second.dispatch_plans[0].recommended_vehicle == "4x4_high_clearance"


def test_safety_agent_handles_sos_and_stalled_team_watchdog() -> None:
    nodes, segments = _network_fixture()
    now = datetime.now(timezone.utc)
    safety = SafetyAgent(llm_client=GeminiAgentClient(api_key=""))

    stalled_team = RescueTeam(
        id="team-stalled",
        name="Convoy Alpha",
        gps=nodes[2].gps,
        status="en_route",
        vehicle_type="standard_truck",
        assigned_order_id="ord-stranded",
        updated_at=now - timedelta(minutes=25),
    )
    backup_team = RescueTeam(
        id="team-rescue",
        name="Rescue Bravo",
        gps=nodes[0].gps,
        status="available",
        vehicle_type="4x4_high_clearance",
        updated_at=now,
    )
    sos_team = RescueTeam(
        id="team-sos-responder",
        name="Medic Charlie",
        gps=nodes[3].gps,
        status="available",
        vehicle_type="ambulance",
        updated_at=now,
    )
    stranded_order = ReliefOrder(
        id="ord-stranded",
        origin_node_id="hub-1",
        destination_node_id="camp-1",
        items=[
            SupplyItem(
                id="sup-med",
                name="Med Kits",
                category="medical",
                quantity=10,
                ready_to_deliver=True,
                cold_chain=True,
                urgency="critical",
            )
        ],
        status="in_transit",
        assigned_team_id="team-stalled",
    )
    sos_alert = SOSAlert(
        id="sos-1",
        reporter_id="camp-medic",
        gps=nodes[4].gps,
        location_node_id="camp-1",
        severity="critical",
        description="Flash flood breach near camp perimeter",
        people_affected=18,
    )

    res = safety.run(
        sos_alerts=[sos_alert],
        teams=[stalled_team, backup_team, sos_team],
        orders=[stranded_order],
        hazards=[],
        segments=segments,
        stall_timeout_minutes=15.0,
        reference_time=now,
    )

    assert "team-stalled" in res.stalled_team_ids
    assert len(res.hq_pins) == 2
    assert len(res.generated_block_reports) >= 2
    assert any(h.danger_rate == 100.0 and h.status == "active" for h in res.new_or_updated_hazards)
    assert len(res.decision.dispatched_rescue_team_ids) == 2
    assert res.reassigned_orders[0].id == "ord-stranded"
    assert res.reassigned_orders[0].assigned_team_id != "team-stalled"


def test_coordinator_agent_enforces_hitl_for_high_danger_and_logs_trace() -> None:
    nodes, segments = _network_fixture()
    coordinator = CoordinatorAgent(llm_client=GeminiAgentClient(api_key=""))

    # Active hazard at camp-1 pushing destination danger_rate > 75 -> triggers HITL approval gate
    camp_hazard = HazardZone(
        id="haz-camp-fire",
        name="Wildfire Perimeter",
        status="active",
        danger_rate=92.0,
        center=nodes[4].gps,
        radius_km=2.5,
        hazard_type="wildfire",
    )
    camps = [
        CampDemandInput(
            camp_id="camp-1",
            camp_name="Riverbend Camp",
            rescued_headcount=40,
            current_water_liters=0.0,
            current_food_packs=200.0,
            current_medical_kits=20.0,
            danger_rate=80.0,
        )
    ]
    inventory = [
        SupplyItem(
            id="w-1",
            name="Drinking Water",
            category="water",
            quantity=500,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="critical",
            location_node_id="hub-1",
        )
    ]
    teams = [
        RescueTeam(
            id="team-1",
            name="Drone Unit 1",
            gps=nodes[0].gps,
            status="available",
            vehicle_type="drone_airdrop",
            capacity_kg=600.0,
        )
    ]

    cycle = coordinator.run_cycle(
        weather=WeatherCondition(severity=40.0),
        nodes=nodes,
        segments=segments,
        hazards=[camp_hazard],
        teams=teams,
        camps=camps,
        inventory=inventory,
    )

    # Dispatches into >75 danger zone must be held for HITL
    assert len(cycle.hitl_pending_order_ids) == 1
    held_order_id = cycle.hitl_pending_order_ids[0]
    assert cycle.routing_result.updated_orders[0].status == "pending"
    assert "HITL" in (cycle.routing_result.updated_orders[0].notes or "")

    # Shared AgentLogEntry negotiation trace records all stages
    roles = [entry.agent_role for entry in cycle.negotiation_trace]
    assert "coordinator" in roles
    assert "triage" in roles
    assert "hazard_monitor" in roles
    assert "inventory" in roles
    assert "routing" in roles

    # Granting HITL approval releases the dispatch
    approved = coordinator.approve_hitl_dispatch(cycle, held_order_id, approver_id="hq-commander")
    assert approved.hitl_pending_order_ids == []
    assert held_order_id in approved.approved_dispatch_order_ids
    assert approved.routing_result.updated_orders[0].status == "dispatched"
