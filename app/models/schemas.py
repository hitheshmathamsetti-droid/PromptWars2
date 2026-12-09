"""Strict Pydantic v2 domain models for emergency response and supply chain coordination."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LocationNodeType = Literal[
    "warehouse",
    "ready_hub",
    "camp",
    "evacuation_site",
    "delivery_point",
]
HazardStatus = Literal["historical", "active"]
TeamStatus = Literal["available", "en_route", "on_site", "returning", "offline"]
VehicleType = Literal[
    "truck",
    "van",
    "ambulance",
    "helicopter",
    "boat",
    "drone",
    "foot",
    "standard_truck",
    "4x4_high_clearance",
    "inflatable_boat",
    "drone_airdrop",
]
UrgencyLevel = Literal["low", "medium", "high", "critical"]
OrderStatus = Literal[
    "pending",
    "approved",
    "dispatched",
    "in_transit",
    "delivered",
    "cancelled",
    "blocked",
]
SOSStatus = Literal["open", "triaged", "dispatched", "resolved", "false_alarm"]
AgentRole = Literal[
    "coordinator",
    "routing",
    "inventory",
    "triage",
    "hazard_monitor",
    "system",
]
LogLevel = Literal["debug", "info", "warning", "error", "critical"]


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class StrictSchema(BaseModel):
    """Base schema enforcing strict Pydantic v2 validation and forbidding extra fields."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class GPSCoordinate(StrictSchema):
    """Geographic coordinate in WGS84 decimal degrees."""

    latitude: float = Field(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees")
    longitude: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees")
    altitude_m: float | None = Field(default=None, description="Optional altitude in meters")


class LocationNode(StrictSchema):
    """Physical node in the emergency logistics and evacuation network."""

    id: str = Field(..., min_length=1, description="Unique location node identifier")
    name: str = Field(..., min_length=1, description="Human-readable location name")
    node_type: LocationNodeType = Field(..., description="Role of the node in the response network")
    gps: GPSCoordinate = Field(..., description="Geographic coordinates of the node")
    capacity: int = Field(default=0, ge=0, description="Nominal capacity (people or supply units)")
    current_occupancy: int = Field(default=0, ge=0, description="Current occupancy or load")
    operational: bool = Field(default=True, description="Whether the node is currently operational")
    accessible_vehicles: list[VehicleType] = Field(
        default_factory=list,
        description="Vehicle types able to reach this node",
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Optional string metadata for the node",
    )


class HazardZone(StrictSchema):
    """Geographic zone representing a historical or active hazard."""

    id: str = Field(..., min_length=1, description="Unique hazard zone identifier")
    name: str = Field(..., min_length=1, description="Descriptive name of the hazard zone")
    status: HazardStatus = Field(..., description="Lifecycle state: historical or active")
    danger_rate: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Danger severity score from 0 (none) to 100 (extreme)",
    )
    center: GPSCoordinate = Field(..., description="Center coordinates of the hazard zone")
    radius_km: float = Field(..., gt=0.0, description="Affected radius in kilometers")
    hazard_type: str = Field(
        default="general",
        min_length=1,
        description="Hazard classification (e.g., flood, wildfire, landslide)",
    )
    reported_at: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp when the hazard was reported",
    )
    resolved_at: datetime | None = Field(
        default=None,
        description="UTC timestamp when the hazard ceased to be active",
    )

    @model_validator(mode="after")
    def _validate_resolution_timestamps(self) -> HazardZone:
        """Ensure historical/active resolution timestamps are consistent."""
        if self.status == "active" and self.resolved_at is not None:
            raise ValueError("An active hazard zone cannot have a resolved_at timestamp")
        if self.resolved_at is not None and self.resolved_at < self.reported_at:
            raise ValueError("resolved_at cannot be earlier than reported_at")
        return self


class RescueTeam(StrictSchema):
    """Mobile emergency response or logistics unit."""

    id: str = Field(..., min_length=1, description="Unique rescue team identifier")
    name: str = Field(..., min_length=1, description="Team callsign or display name")
    gps: GPSCoordinate = Field(..., description="Current GPS coordinates of the team")
    status: TeamStatus = Field(..., description="Current operational status")
    vehicle_type: VehicleType = Field(..., description="Primary vehicle or transport mode")
    capacity_kg: float = Field(default=500.0, gt=0.0, description="Maximum cargo payload in kg")
    cold_chain_capable: bool = Field(
        default=False,
        description="Whether the vehicle supports temperature-controlled cargo",
    )
    assigned_order_id: str | None = Field(
        default=None,
        description="Assigned relief order identifier, if any",
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        description="Last telemetry update timestamp (UTC)",
    )


class SupplyItem(StrictSchema):
    """Inventory or requested relief supply item."""

    id: str = Field(..., min_length=1, description="Unique SKU or supply item identifier")
    name: str = Field(..., min_length=1, description="Supply item name")
    category: str = Field(
        default="general",
        min_length=1,
        description="Supply category (e.g., medical, water, food, shelter)",
    )
    quantity: int = Field(..., ge=0, description="Item quantity available or requested")
    unit: str = Field(default="units", min_length=1, description="Unit of measurement")
    ready_to_deliver: bool = Field(
        ...,
        description="Whether the item is staged and ready for immediate dispatch",
    )
    cold_chain: bool = Field(
        ...,
        description="Whether the item requires cold-chain handling",
    )
    urgency: UrgencyLevel = Field(..., description="Dispatch urgency level")
    unit_weight_kg: float = Field(default=1.0, gt=0.0, description="Weight per unit in kg")
    location_node_id: str | None = Field(
        default=None,
        description="Current storage location node ID, if staged",
    )


class ReliefOrder(StrictSchema):
    """Coordinated supply dispatch order between two location nodes."""

    id: str = Field(..., min_length=1, description="Unique relief order identifier")
    origin_node_id: str = Field(..., min_length=1, description="Origin node ID")
    destination_node_id: str = Field(..., min_length=1, description="Destination node ID")
    items: list[SupplyItem] = Field(
        ...,
        min_length=1,
        description="Non-empty list of supply items included in this order",
    )
    priority: UrgencyLevel = Field(default="high", description="Overall order priority")
    status: OrderStatus = Field(default="pending", description="Current order lifecycle state")
    assigned_team_id: str | None = Field(
        default=None,
        description="Assigned rescue team ID, if dispatched",
    )
    sos_alert_id: str | None = Field(
        default=None,
        description="Associated SOS alert ID, if spawned from an alert",
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp when the order was created",
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp of the latest status update",
    )
    notes: str | None = Field(default=None, description="Optional operational notes")

    @model_validator(mode="after")
    def _validate_distinct_endpoints(self) -> ReliefOrder:
        """Ensure origin and destination nodes are distinct."""
        if self.origin_node_id == self.destination_node_id:
            raise ValueError("origin_node_id and destination_node_id must be different")
        return self


class SOSAlert(StrictSchema):
    """Incoming emergency distress signal requiring triage and response."""

    id: str = Field(..., min_length=1, description="Unique SOS alert identifier")
    reporter_id: str = Field(..., min_length=1, description="Identifier of the alert reporter")
    gps: GPSCoordinate = Field(..., description="GPS coordinates of the emergency")
    location_node_id: str | None = Field(
        default=None,
        description="Nearest or associated location node ID, if known",
    )
    severity: UrgencyLevel = Field(..., description="Assessed emergency severity")
    status: SOSStatus = Field(default="open", description="Current triage status")
    description: str = Field(..., min_length=1, description="Summary of the reported emergency")
    people_affected: int = Field(default=1, ge=0, description="Estimated number of people affected")
    requested_items: list[SupplyItem] = Field(
        default_factory=list,
        description="Urgent supplies requested by the reporter",
    )
    assigned_team_id: str | None = Field(
        default=None,
        description="Assigned rescue team ID, if dispatched",
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp when the SOS alert was received",
    )


class AgentLogEntry(StrictSchema):
    """Structured audit log entry emitted by an AI coordination agent."""

    id: str = Field(..., min_length=1, description="Unique log entry identifier")
    timestamp: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp of the logged event",
    )
    agent_name: str = Field(..., min_length=1, description="Identifier of the emitting agent")
    agent_role: AgentRole = Field(
        default="coordinator",
        description="Functional role of the emitting agent",
    )
    action: str = Field(..., min_length=1, description="Action or decision performed")
    level: LogLevel = Field(default="info", description="Log severity level")
    summary: str = Field(..., min_length=1, description="Human-readable summary of the event")
    related_entity_ids: list[str] = Field(
        default_factory=list,
        description="Identifiers of related nodes, orders, teams, hazards, or alerts",
    )
    payload: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict,
        description="Structured scalar telemetry and decision metadata",
    )
