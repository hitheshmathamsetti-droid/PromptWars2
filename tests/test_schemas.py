"""Unit tests for strict Pydantic v2 domain schemas."""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.models.schemas import (
    AgentLogEntry,
    GPSCoordinate,
    HazardZone,
    LocationNode,
    ReliefOrder,
    RescueTeam,
    SOSAlert,
    SupplyItem,
)


def _sample_gps() -> GPSCoordinate:
    return GPSCoordinate(latitude=37.7749, longitude=-122.4194)


def _sample_supply_item() -> SupplyItem:
    return SupplyItem(
        id="sup-001",
        name="Insulin Vials",
        category="medical",
        quantity=50,
        unit="boxes",
        ready_to_deliver=True,
        cold_chain=True,
        urgency="critical",
        unit_weight_kg=0.5,
        location_node_id="wh-001",
    )


@pytest.mark.parametrize(
    "node_type",
    ["warehouse", "ready_hub", "camp", "evacuation_site", "delivery_point"],
)
def test_location_node_supports_all_required_types(node_type: str) -> None:
    node = LocationNode(
        id=f"node-{node_type}",
        name=f"Test {node_type}",
        node_type=node_type,  # type: ignore[arg-type]
        gps=_sample_gps(),
        capacity=1000,
        current_occupancy=250,
    )
    assert node.node_type == node_type
    assert node.operational is True


def test_location_node_rejects_invalid_type_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        LocationNode(
            id="node-bad",
            name="Bad Node",
            node_type="port",  # type: ignore[arg-type]
            gps=_sample_gps(),
        )

    with pytest.raises(ValidationError):
        LocationNode(
            id="node-extra",
            name="Extra Field Node",
            node_type="warehouse",
            gps=_sample_gps(),
            unknown_field="nope",  # type: ignore[call-arg]
        )


def test_hazard_zone_bounds_and_status_rules() -> None:
    now = datetime.now(timezone.utc)
    active = HazardZone(
        id="haz-001",
        name="River Flood Zone",
        status="active",
        danger_rate=85.5,
        center=_sample_gps(),
        radius_km=4.2,
        hazard_type="flood",
        reported_at=now,
    )
    assert active.danger_rate == 85.5

    historical = HazardZone(
        id="haz-002",
        name="Past Landslide",
        status="historical",
        danger_rate=0.0,
        center=_sample_gps(),
        radius_km=1.5,
        reported_at=now - timedelta(hours=5),
        resolved_at=now,
    )
    assert historical.status == "historical"

    with pytest.raises(ValidationError):
        HazardZone(
            id="haz-over",
            name="Over Max Danger",
            status="active",
            danger_rate=100.1,
            center=_sample_gps(),
            radius_km=1.0,
        )

    with pytest.raises(ValidationError):
        HazardZone(
            id="haz-under",
            name="Negative Danger",
            status="historical",
            danger_rate=-1.0,
            center=_sample_gps(),
            radius_km=1.0,
        )

    with pytest.raises(ValidationError):
        HazardZone(
            id="haz-active-resolved",
            name="Invalid Active Resolved",
            status="active",
            danger_rate=50.0,
            center=_sample_gps(),
            radius_km=2.0,
            resolved_at=now,
        )


def test_rescue_team_strict_validation() -> None:
    team = RescueTeam(
        id="team-alpha",
        name="Alpha Response",
        gps=_sample_gps(),
        status="available",
        vehicle_type="helicopter",
        capacity_kg=1200.0,
        cold_chain_capable=True,
    )
    assert team.id == "team-alpha"
    assert team.vehicle_type == "helicopter"

    with pytest.raises(ValidationError):
        RescueTeam(
            id=123,  # type: ignore[arg-type]
            name="Numeric ID",
            gps=_sample_gps(),
            status="available",
            vehicle_type="truck",
        )


def test_supply_item_strict_types() -> None:
    item = _sample_supply_item()
    assert item.quantity == 50
    assert item.ready_to_deliver is True
    assert item.cold_chain is True
    assert item.urgency == "critical"

    # Strict mode rejects string-to-bool and string-to-int coercions
    with pytest.raises(ValidationError):
        SupplyItem(
            id="sup-bad-bool",
            name="Water",
            quantity=10,
            ready_to_deliver="true",  # type: ignore[arg-type]
            cold_chain=False,
            urgency="high",
        )

    with pytest.raises(ValidationError):
        SupplyItem(
            id="sup-bad-qty",
            name="Water",
            quantity="10",  # type: ignore[arg-type]
            ready_to_deliver=True,
            cold_chain=False,
            urgency="high",
        )


def test_relief_order_requires_items_and_distinct_nodes() -> None:
    order = ReliefOrder(
        id="ord-001",
        origin_node_id="wh-001",
        destination_node_id="camp-001",
        items=[_sample_supply_item()],
        priority="critical",
        status="pending",
    )
    assert len(order.items) == 1

    with pytest.raises(ValidationError):
        ReliefOrder(
            id="ord-same-node",
            origin_node_id="wh-001",
            destination_node_id="wh-001",
            items=[_sample_supply_item()],
        )

    with pytest.raises(ValidationError):
        ReliefOrder(
            id="ord-empty",
            origin_node_id="wh-001",
            destination_node_id="camp-001",
            items=[],
        )


def test_sos_alert_and_agent_log_entry_json_roundtrip() -> None:
    alert = SOSAlert(
        id="sos-001",
        reporter_id="beacon-42",
        gps=_sample_gps(),
        severity="critical",
        description="Medical evacuation and insulin needed",
        people_affected=12,
        requested_items=[_sample_supply_item()],
    )
    alert_restored = SOSAlert.model_validate_json(alert.model_dump_json())
    assert alert_restored == alert

    log = AgentLogEntry(
        id="log-001",
        agent_name="DispatchCoordinator",
        agent_role="coordinator",
        action="assign_rescue_team",
        level="info",
        summary="Assigned Alpha Response to SOS sos-001",
        related_entity_ids=["sos-001", "team-alpha"],
        payload={"eta_minutes": 14, "cold_chain": True},
    )
    log_restored = AgentLogEntry.model_validate_json(log.model_dump_json())
    assert log_restored == log
