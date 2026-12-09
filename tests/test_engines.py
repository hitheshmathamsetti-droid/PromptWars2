"""Unit tests for deterministic risk, demand, and routing engines."""

from datetime import datetime, timedelta, timezone

import pytest

from app.agents.base import GeminiAgentClient
from app.agents.inventory_agent import InventoryAgent
from app.engines.demand_engine import (
    CampDemandInput,
    calculate_camp_demand,
    deficits_to_supply_items,
    rank_camps_by_triage,
)
from app.engines.risk_engine import (
    FieldReport,
    RoadSegment,
    WeatherCondition,
    assess_network_risk,
    assess_segment_risk,
    assess_zone_risk,
)
from app.engines.routing_engine import (
    NoSafeRouteError,
    compute_route,
    monitor_and_recalculate_route,
    recommend_vehicle_type,
)
from app.models.schemas import GPSCoordinate, HazardZone, LocationNode, SupplyItem


def _make_nodes() -> list[LocationNode]:
    return [
        LocationNode(
            id="wh-1",
            name="Central Warehouse",
            node_type="warehouse",
            gps=GPSCoordinate(latitude=37.7700, longitude=-122.4200),
        ),
        LocationNode(
            id="hub-north",
            name="North Ready Hub",
            node_type="ready_hub",
            gps=GPSCoordinate(latitude=37.7850, longitude=-122.4100),
        ),
        LocationNode(
            id="hub-south",
            name="South Ready Hub",
            node_type="ready_hub",
            gps=GPSCoordinate(latitude=37.7550, longitude=-122.4100),
        ),
        LocationNode(
            id="camp-1",
            name="Hilltop Camp",
            node_type="camp",
            gps=GPSCoordinate(latitude=37.7700, longitude=-122.3900),
        ),
    ]


def _make_segments(nodes: list[LocationNode]) -> list[RoadSegment]:
    by_id = {n.id: n for n in nodes}
    return [
        RoadSegment(
            id="seg-north-1",
            from_node_id="wh-1",
            to_node_id="hub-north",
            start_gps=by_id["wh-1"].gps,
            end_gps=by_id["hub-north"].gps,
            distance_km=2.0,
            base_speed_kmh=60.0,
            terrain="paved",
        ),
        RoadSegment(
            id="seg-north-2",
            from_node_id="hub-north",
            to_node_id="camp-1",
            start_gps=by_id["hub-north"].gps,
            end_gps=by_id["camp-1"].gps,
            distance_km=2.5,
            base_speed_kmh=60.0,
            terrain="paved",
        ),
        RoadSegment(
            id="seg-south-1",
            from_node_id="wh-1",
            to_node_id="hub-south",
            start_gps=by_id["wh-1"].gps,
            end_gps=by_id["hub-south"].gps,
            distance_km=3.0,
            base_speed_kmh=45.0,
            terrain="unpaved",
        ),
        RoadSegment(
            id="seg-south-2",
            from_node_id="hub-south",
            to_node_id="camp-1",
            start_gps=by_id["hub-south"].gps,
            end_gps=by_id["camp-1"].gps,
            distance_km=3.5,
            base_speed_kmh=45.0,
            terrain="mountain",
        ),
    ]


def test_risk_engine_combines_weather_hazards_and_field_reports() -> None:
    nodes = _make_nodes()
    segments = _make_segments(nodes)
    seg = segments[0]

    calm_weather = WeatherCondition(severity=10.0)
    storm_weather = WeatherCondition(
        severity=70.0, precipitation_mm_hr=30.0, wind_speed_kmh=65.0, visibility_km=1.0
    )
    active_hazard = HazardZone(
        id="haz-active",
        name="Bridge Washout",
        status="active",
        danger_rate=85.0,
        center=seg.start_gps,
        radius_km=3.0,
        hazard_type="flood",
    )
    historical_hazard = HazardZone(
        id="haz-hist",
        name="Old Flood Plain",
        status="historical",
        danger_rate=60.0,
        center=seg.end_gps,
        radius_km=3.0,
        hazard_type="flood",
    )

    low_risk = assess_segment_risk(seg, calm_weather, [historical_hazard])
    high_risk = assess_segment_risk(seg, storm_weather, [historical_hazard, active_hazard])
    assert 0.0 <= low_risk.danger_rate < high_risk.danger_rate <= 100.0

    # 2-tap Blocked report forces >= 95 and is_blocked=True
    now = datetime.now(timezone.utc)
    blocked_report = FieldReport(
        id="rep-1",
        reporter_id="unit-1",
        status="Blocked",
        segment_id=seg.id,
        reported_at=now,
    )
    blocked_risk = assess_segment_risk(seg, calm_weather, [], [blocked_report])
    assert blocked_risk.is_blocked is True
    assert blocked_risk.danger_rate >= 95.0

    # Newer Safe report overrides older Flooded report
    older_flooded = FieldReport(
        id="rep-2",
        reporter_id="unit-2",
        status="Flooded",
        segment_id=seg.id,
        reported_at=now - timedelta(minutes=20),
    )
    newer_safe = FieldReport(
        id="rep-3",
        reporter_id="unit-2",
        status="Safe",
        segment_id=seg.id,
        reported_at=now,
    )
    resolved_risk = assess_segment_risk(seg, storm_weather, [], [older_flooded, newer_safe])
    assert resolved_risk.is_flooded is False
    assert resolved_risk.is_blocked is False

    # Zone & network assessment
    zone_risk = assess_zone_risk(nodes[0], storm_weather, [active_hazard])
    assert zone_risk.target_kind == "zone"
    assert zone_risk.danger_rate > 50.0

    network_report = assess_network_risk(segments, nodes, storm_weather, [active_hazard])
    assert set(network_report.segment_risks.keys()) == {s.id for s in segments}
    assert set(network_report.zone_risks.keys()) == {n.id for n in nodes}


def test_demand_engine_calculates_supplies_countdown_and_triage_ranking() -> None:
    urgent_camp = CampDemandInput(
        camp_id="camp-urgent",
        camp_name="Riverbend Camp",
        rescued_headcount=200,
        critical_patients=5,
        current_water_liters=100.0,  # 200 * 3 / 24 = 25 L/hr -> 4 hours left
        current_food_packs=400.0,
        current_medical_kits=50.0,
        danger_rate=80.0,
    )
    stable_camp = CampDemandInput(
        camp_id="camp-stable",
        camp_name="Ridge Camp",
        rescued_headcount=50,
        current_water_liters=500.0,
        current_food_packs=300.0,
        current_medical_kits=50.0,
        danger_rate=15.0,
    )

    urgent_eval = calculate_camp_demand(urgent_camp)
    assert urgent_eval.required_water_liters == 600.0
    assert urgent_eval.required_food_packs == 400.0
    assert urgent_eval.water_deficit_liters == 500.0
    assert urgent_eval.limiting_resource == "water"
    assert urgent_eval.hours_remaining == 4.0
    assert urgent_eval.urgency == "critical"

    ranked = rank_camps_by_triage([stable_camp, urgent_camp])
    assert [c.camp_id for c in ranked] == ["camp-urgent", "camp-stable"]
    assert ranked[0].triage_score > ranked[1].triage_score

    supply_items = deficits_to_supply_items(urgent_eval, cold_chain_medical=True)
    assert any(item.category == "water" and item.quantity == 500 for item in supply_items)
    assert not any(item.category == "food" for item in supply_items)


def test_routing_engine_astar_dijkstra_avoidance_rerouting_and_vehicles() -> None:
    nodes = _make_nodes()
    segments = _make_segments(nodes)
    calm = WeatherCondition(severity=5.0)
    baseline_risks = assess_network_risk(segments, nodes, calm, []).segment_risks

    # Initially north paved corridor is faster -> standard_truck
    astar_route = compute_route(
        "wh-1", "camp-1", nodes, segments, baseline_risks, algorithm="astar"
    )
    dijkstra_route = compute_route(
        "wh-1", "camp-1", nodes, segments, baseline_risks, algorithm="dijkstra"
    )
    assert astar_route.node_path == ["wh-1", "hub-north", "camp-1"]
    assert dijkstra_route.node_path == astar_route.node_path
    assert astar_route.recommended_vehicle == "standard_truck"
    assert astar_route.recalculated is False

    # North corridor becomes dangerous/blocked -> auto recalculates via south mountain corridor (4x4)
    block_north = FieldReport(
        id="rep-block",
        reporter_id="scout-1",
        status="Blocked",
        segment_id="seg-north-1",
    )
    updated_risks = assess_network_risk(segments, nodes, calm, [], [block_north]).segment_risks
    rerouted = monitor_and_recalculate_route(
        astar_route, nodes, segments, updated_risks
    )
    assert rerouted.recalculated is True
    assert rerouted.node_path == ["wh-1", "hub-south", "camp-1"]
    assert rerouted.recommended_vehicle == "4x4_high_clearance"

    # Flooded south route recommends inflatable_boat
    flood_south = FieldReport(
        id="rep-flood",
        reporter_id="scout-2",
        status="Flooded",
        segment_id="seg-south-1",
    )
    flood_risks = assess_network_risk(
        segments, nodes, calm, [], [block_north, flood_south]
    ).segment_risks
    boat_route = compute_route(
        "wh-1", "camp-1", nodes, segments, flood_risks, urgency="medium"
    )
    assert boat_route.recommended_vehicle == "inflatable_boat"

    # Critical cold-chain across high danger recommends drone_airdrop
    vehicle, _ = recommend_vehicle_type(
        max_danger_rate=65.0,
        has_flooded_segment=True,
        terrains=["paved"],
        cold_chain=True,
        urgency="critical",
        ground_route_available=True,
    )
    assert vehicle == "drone_airdrop"

    # All ground paths blocked -> airdrop fallback or NoSafeRouteError when disabled
    block_south = FieldReport(
        id="rep-block-2",
        reporter_id="scout-3",
        status="Blocked",
        segment_id="seg-south-1",
    )
    severed_risks = assess_network_risk(
        segments, nodes, calm, [], [block_north, block_south]
    ).segment_risks
    airdrop = compute_route(
        "wh-1", "camp-1", nodes, segments, severed_risks, allow_airdrop_fallback=True
    )
    assert airdrop.fallback_airdrop_used is True
    assert airdrop.recommended_vehicle == "drone_airdrop"

    with pytest.raises(NoSafeRouteError):
        compute_route(
            "wh-1", "camp-1", nodes, segments, severed_risks, allow_airdrop_fallback=False
        )


def test_dynamic_rerouting_when_road_floods() -> None:
    nodes = _make_nodes()
    segments = _make_segments(nodes)
    storm = WeatherCondition(severity=45.0, precipitation_mm_hr=25.0)
    base_risks = assess_network_risk(segments, nodes, storm, []).segment_risks

    initial_route = compute_route("wh-1", "camp-1", nodes, segments, base_risks, algorithm="astar")
    assert initial_route.node_path == ["wh-1", "hub-north", "camp-1"]

    # Flood report on seg-north-1 raises its danger_rate >= 70 threshold -> triggers rerouting
    flood_report = FieldReport(
        id="rep-flood-north",
        reporter_id="scout-flood",
        status="Flooded",
        segment_id="seg-north-1",
    )
    flood_risks = assess_network_risk(segments, nodes, storm, [], [flood_report]).segment_risks
    assert flood_risks["seg-north-1"].is_flooded is True
    assert flood_risks["seg-north-1"].danger_rate >= 70.0

    rerouted = monitor_and_recalculate_route(initial_route, nodes, segments, flood_risks)
    assert rerouted.recalculated is True
    assert rerouted.node_path == ["wh-1", "hub-south", "camp-1"]
    assert rerouted.recommended_vehicle == "4x4_high_clearance"


def test_multi_supplier_partial_splitting_from_camp_demand() -> None:
    nodes = _make_nodes()
    # Add a second warehouse for 3-way partial splitting
    nodes.append(
        LocationNode(
            id="wh-2",
            name="Backup Warehouse",
            node_type="warehouse",
            gps=GPSCoordinate(latitude=37.7650, longitude=-122.4350),
        )
    )
    camp = CampDemandInput(
        camp_id="camp-1",
        camp_name="Hilltop Camp",
        rescued_headcount=100,  # requires 300L water over 24h
        current_water_liters=0.0,
        current_food_packs=200.0,
        current_medical_kits=15.0,
        danger_rate=30.0,
    )
    inventory = [
        SupplyItem(
            id="sup-hubn",
            name="Water Hub N",
            category="water",
            quantity=100,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="high",
            location_node_id="hub-north",
        ),
        SupplyItem(
            id="sup-wh1",
            name="Water WH1",
            category="water",
            quantity=120,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="high",
            location_node_id="wh-1",
        ),
        SupplyItem(
            id="sup-wh2",
            name="Water WH2",
            category="water",
            quantity=200,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="medium",
            location_node_id="wh-2",
        ),
    ]

    agent = InventoryAgent(llm_client=GeminiAgentClient(api_key=""))
    plan = agent.run([camp], nodes, inventory)
    assert plan.fulfillments[0].fully_fulfilled is True
    assert plan.fulfillments[0].split_across_suppliers is True
    assert len(plan.relief_orders) == 3
    assert sum(o.items[0].quantity for o in plan.relief_orders) == 300
    assert {o.origin_node_id for o in plan.relief_orders} == {"hub-north", "wh-1", "wh-2"}
