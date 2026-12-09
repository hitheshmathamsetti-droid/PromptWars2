"""Deterministic geospatial risk calculation engine for road segments and zones."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field

from app.models.schemas import (
    GPSCoordinate,
    HazardZone,
    LocationNode,
    StrictSchema,
    VehicleType,
)

FieldReportStatus = Literal["Flooded", "Blocked", "Safe"]
TerrainType = Literal["paved", "unpaved", "mountain", "coastal", "urban"]

EARTH_RADIUS_KM = 6371.0088


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp a numeric score into [low, high]."""
    return max(low, min(high, value))


def haversine_km(point_a: GPSCoordinate, point_b: GPSCoordinate) -> float:
    """Compute great-circle distance in kilometers between two GPS coordinates."""
    lat1 = math.radians(point_a.latitude)
    lon1 = math.radians(point_a.longitude)
    lat2 = math.radians(point_b.latitude)
    lon2 = math.radians(point_b.longitude)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    sin_dlat = math.sin(dlat / 2.0)
    sin_dlon = math.sin(dlon / 2.0)

    a = sin_dlat * sin_dlat + math.cos(lat1) * math.cos(lat2) * sin_dlon * sin_dlon
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


def point_to_segment_distance_km(
    point: GPSCoordinate,
    seg_start: GPSCoordinate,
    seg_end: GPSCoordinate,
) -> float:
    """Compute approximate shortest distance in km from a GPS point to a road segment."""
    mid_lat_rad = math.radians((seg_start.latitude + seg_end.latitude) / 2.0)
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * max(0.05, math.cos(mid_lat_rad))

    px = (point.longitude - seg_start.longitude) * km_per_deg_lon
    py = (point.latitude - seg_start.latitude) * km_per_deg_lat
    bx = (seg_end.longitude - seg_start.longitude) * km_per_deg_lon
    by = (seg_end.latitude - seg_start.latitude) * km_per_deg_lat

    seg_len_sq = bx * bx + by * by
    if seg_len_sq <= 1e-12:
        return math.hypot(px, py)

    t = max(0.0, min(1.0, (px * bx + py * by) / seg_len_sq))
    proj_x = t * bx
    proj_y = t * by
    return math.hypot(px - proj_x, py - proj_y)


class WeatherCondition(StrictSchema):
    """Live regional or local weather severity snapshot."""

    severity: float = Field(..., ge=0.0, le=100.0, description="Overall weather severity 0-100")
    precipitation_mm_hr: float = Field(default=0.0, ge=0.0, description="Rainfall rate in mm/hr")
    wind_speed_kmh: float = Field(default=0.0, ge=0.0, description="Sustained wind speed in km/h")
    visibility_km: float = Field(default=10.0, ge=0.0, description="Horizontal visibility in km")


class FieldReport(StrictSchema):
    """Responder 2-tap field report indicating road or zone condition."""

    id: str = Field(..., min_length=1, description="Unique field report identifier")
    reporter_id: str = Field(..., min_length=1, description="Responder or unit identifier")
    status: FieldReportStatus = Field(..., description="2-tap report status: Flooded, Blocked, Safe")
    segment_id: str | None = Field(default=None, description="Target road segment ID, if known")
    zone_id: str | None = Field(default=None, description="Target zone or node ID, if known")
    gps: GPSCoordinate | None = Field(default=None, description="Optional GPS coordinate of report")
    reported_at: datetime = Field(default_factory=_utc_now, description="UTC report timestamp")
    confidence: float = Field(default=1.0, gt=0.0, le=1.0, description="Report reliability weight")


class RoadSegment(StrictSchema):
    """Directed or bidirectional road edge connecting two location nodes."""

    id: str = Field(..., min_length=1, description="Unique road segment identifier")
    from_node_id: str = Field(..., min_length=1, description="Origin location node ID")
    to_node_id: str = Field(..., min_length=1, description="Destination location node ID")
    start_gps: GPSCoordinate = Field(..., description="Start coordinates of the segment")
    end_gps: GPSCoordinate = Field(..., description="End coordinates of the segment")
    distance_km: float = Field(..., gt=0.0, description="Physical road length in kilometers")
    base_speed_kmh: float = Field(default=50.0, gt=0.0, description="Nominal speed limit in km/h")
    terrain: TerrainType = Field(default="paved", description="Road surface/terrain classification")
    bidirectional: bool = Field(default=True, description="Whether traffic can travel both ways")
    passable_vehicles: list[VehicleType] = Field(
        default_factory=list,
        description="Optional explicit allowlist of vehicle types",
    )


class RiskAssessment(StrictSchema):
    """Computed 0-100 risk breakdown for a road segment or location zone."""

    target_id: str = Field(..., min_length=1, description="Assessed segment or zone ID")
    target_kind: Literal["segment", "zone"] = Field(..., description="Type of assessed target")
    danger_rate: float = Field(..., ge=0.0, le=100.0, description="Composite danger rate (0-100)")
    weather_score: float = Field(..., ge=0.0, le=100.0, description="Live weather severity component")
    historical_hazard_score: float = Field(
        ..., ge=0.0, le=100.0, description="Historical hazard predisposition score"
    )
    active_hazard_score: float = Field(
        ..., ge=0.0, le=100.0, description="Active hazard zone exposure score"
    )
    field_report_adjustment: float = Field(
        ..., description="Net danger adjustment applied from responder 2-tap reports"
    )
    dominant_factor: str = Field(..., min_length=1, description="Primary contributor to danger_rate")
    is_blocked: bool = Field(default=False, description="True if latest field reports mark Blocked")
    is_flooded: bool = Field(default=False, description="True if latest field reports mark Flooded")


class NetworkRiskReport(StrictSchema):
    """Batch risk evaluation across all road segments and location zones."""

    segment_risks: dict[str, RiskAssessment] = Field(default_factory=dict)
    zone_risks: dict[str, RiskAssessment] = Field(default_factory=dict)


def _hazard_influence_at_distance(hazard: HazardZone, distance_km: float) -> float:
    """Compute spatial hazard contribution (0-100) using linear core + buffer decay."""
    if distance_km <= hazard.radius_km:
        decay = 1.0 - 0.35 * (distance_km / hazard.radius_km)
        return _clamp(hazard.danger_rate * decay)
    buffer_limit = hazard.radius_km * 1.25
    if distance_km < buffer_limit:
        falloff = (buffer_limit - distance_km) / (0.25 * hazard.radius_km)
        return _clamp(hazard.danger_rate * 0.65 * falloff)
    return 0.0


def _combine_noisy_or(scores: list[float]) -> float:
    """Combine multiple 0-100 scores monotonically without exceeding 100."""
    if not scores:
        return 0.0
    survival = 1.0
    for score in scores:
        survival *= 1.0 - (_clamp(score) / 100.0)
    return _clamp(100.0 * (1.0 - survival))


def _effective_weather_score(weather: WeatherCondition) -> float:
    """Compute effective 0-100 weather severity incorporating extremes if present."""
    precip_bonus = min(15.0, weather.precipitation_mm_hr * 0.25)
    wind_bonus = min(15.0, max(0.0, weather.wind_speed_kmh - 40.0) * 0.25)
    vis_penalty = min(15.0, max(0.0, (2.0 - weather.visibility_km) * 7.5))
    return _clamp(max(weather.severity, weather.severity * 0.85 + precip_bonus + wind_bonus + vis_penalty))


def _resolve_field_reports(
    reports: list[FieldReport],
) -> tuple[float, bool, bool]:
    """Resolve matching 2-tap responder reports, prioritizing the most recent status."""
    if not reports:
        return 0.0, False, False

    ordered = sorted(reports, key=lambda r: r.reported_at)
    latest = ordered[-1]

    if latest.status == "Blocked":
        return 45.0 * latest.confidence, True, False
    if latest.status == "Flooded":
        return 35.0 * latest.confidence, False, True
    # "Safe" confirmation dampens baseline hazard/weather suspicion
    return -25.0 * latest.confidence, False, False


def _compute_composite_risk(
    target_id: str,
    target_kind: Literal["segment", "zone"],
    weather_score: float,
    historical_score: float,
    active_score: float,
    matching_reports: list[FieldReport],
) -> RiskAssessment:
    """Combine weather, historical, active hazards, and 2-tap field reports into 0-100 danger."""
    env_survival = (
        (1.0 - 0.85 * (active_score / 100.0))
        * (1.0 - 0.45 * (weather_score / 100.0))
        * (1.0 - 0.30 * (historical_score / 100.0))
    )
    base_danger = 100.0 * (1.0 - env_survival)

    adjustment, is_blocked, is_flooded = _resolve_field_reports(matching_reports)
    danger = base_danger + adjustment

    if is_blocked:
        danger = max(danger, 95.0)
    elif is_flooded:
        danger = max(danger, 72.0)

    danger = round(_clamp(danger), 2)

    contributions = {
        "active_hazard": 0.85 * active_score,
        "weather": 0.45 * weather_score,
        "historical_hazard": 0.30 * historical_score,
        "field_report": max(0.0, adjustment),
    }
    dominant_factor = max(contributions, key=lambda k: contributions[k])
    if is_blocked:
        dominant_factor = "field_report_blocked"
    elif is_flooded and adjustment >= contributions["active_hazard"]:
        dominant_factor = "field_report_flooded"
    elif danger == 0.0:
        dominant_factor = "none"

    return RiskAssessment(
        target_id=target_id,
        target_kind=target_kind,
        danger_rate=danger,
        weather_score=round(weather_score, 2),
        historical_hazard_score=round(historical_score, 2),
        active_hazard_score=round(active_score, 2),
        field_report_adjustment=round(adjustment, 2),
        dominant_factor=dominant_factor,
        is_blocked=is_blocked,
        is_flooded=is_flooded,
    )


def assess_segment_risk(
    segment: RoadSegment,
    weather: WeatherCondition,
    hazards: list[HazardZone],
    field_reports: list[FieldReport] | None = None,
    spatial_report_radius_km: float = 0.5,
) -> RiskAssessment:
    """Compute a deterministic 0-100 danger_rate for a road segment."""
    weather_score = _effective_weather_score(weather)

    active_influences: list[float] = []
    historical_influences: list[float] = []
    for hazard in hazards:
        dist = point_to_segment_distance_km(hazard.center, segment.start_gps, segment.end_gps)
        influence = _hazard_influence_at_distance(hazard, dist)
        if influence <= 0.0:
            continue
        if hazard.status == "active":
            active_influences.append(influence)
        else:
            historical_influences.append(influence)

    active_score = _combine_noisy_or(active_influences)
    historical_score = _combine_noisy_or(historical_influences)

    matching_reports: list[FieldReport] = []
    for report in field_reports or []:
        if report.segment_id == segment.id:
            matching_reports.append(report)
        elif report.segment_id is None and report.gps is not None:
            dist = point_to_segment_distance_km(report.gps, segment.start_gps, segment.end_gps)
            if dist <= spatial_report_radius_km:
                matching_reports.append(report)

    return _compute_composite_risk(
        target_id=segment.id,
        target_kind="segment",
        weather_score=weather_score,
        historical_score=historical_score,
        active_score=active_score,
        matching_reports=matching_reports,
    )


def assess_zone_risk(
    zone: LocationNode | HazardZone,
    weather: WeatherCondition,
    hazards: list[HazardZone],
    field_reports: list[FieldReport] | None = None,
    default_zone_radius_km: float = 1.0,
) -> RiskAssessment:
    """Compute a deterministic 0-100 danger_rate for a LocationNode or HazardZone."""
    if isinstance(zone, LocationNode):
        center = zone.gps
        radius_km = default_zone_radius_km
    else:
        center = zone.center
        radius_km = zone.radius_km

    weather_score = _effective_weather_score(weather)

    active_influences: list[float] = []
    historical_influences: list[float] = []
    for hazard in hazards:
        dist = haversine_km(center, hazard.center)
        influence = _hazard_influence_at_distance(hazard, dist)
        if influence <= 0.0:
            continue
        if hazard.status == "active":
            active_influences.append(influence)
        else:
            historical_influences.append(influence)

    active_score = _combine_noisy_or(active_influences)
    historical_score = _combine_noisy_or(historical_influences)

    matching_reports: list[FieldReport] = []
    for report in field_reports or []:
        if report.zone_id == zone.id:
            matching_reports.append(report)
        elif report.zone_id is None and report.gps is not None:
            if haversine_km(center, report.gps) <= radius_km:
                matching_reports.append(report)

    return _compute_composite_risk(
        target_id=zone.id,
        target_kind="zone",
        weather_score=weather_score,
        historical_score=historical_score,
        active_score=active_score,
        matching_reports=matching_reports,
    )


def assess_network_risk(
    segments: list[RoadSegment],
    zones: list[LocationNode | HazardZone],
    weather: WeatherCondition,
    hazards: list[HazardZone],
    field_reports: list[FieldReport] | None = None,
) -> NetworkRiskReport:
    """Assess danger_rate across all road segments and zones in one deterministic pass."""
    segment_risks = {
        seg.id: assess_segment_risk(seg, weather, hazards, field_reports)
        for seg in segments
    }
    zone_risks = {
        zone.id: assess_zone_risk(zone, weather, hazards, field_reports)
        for zone in zones
    }
    return NetworkRiskReport(segment_risks=segment_risks, zone_risks=zone_risks)
