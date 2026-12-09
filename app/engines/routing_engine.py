"""Deterministic NetworkX routing, hazard avoidance, rerouting, and vehicle selection engine."""

from __future__ import annotations

from typing import Literal

import networkx as nx
from pydantic import Field

from app.engines.risk_engine import (
    RiskAssessment,
    RoadSegment,
    TerrainType,
    haversine_km,
)
from app.models.schemas import LocationNode, StrictSchema, UrgencyLevel

RoutingAlgorithm = Literal["dijkstra", "astar"]
RecommendedVehicleType = Literal[
    "standard_truck",
    "4x4_high_clearance",
    "inflatable_boat",
    "drone_airdrop",
]


class NoSafeRouteError(RuntimeError):
    """Raised when no passable route exists and airdrop fallback is disabled."""


class RoutePlan(StrictSchema):
    """Computed emergency dispatch route and vehicle recommendation."""

    origin_node_id: str = Field(..., min_length=1)
    destination_node_id: str = Field(..., min_length=1)
    node_path: list[str] = Field(..., min_length=1)
    segment_ids: list[str] = Field(default_factory=list)
    total_distance_km: float = Field(..., ge=0.0)
    estimated_time_minutes: float = Field(..., ge=0.0)
    max_segment_danger_rate: float = Field(..., ge=0.0, le=100.0)
    average_danger_rate: float = Field(..., ge=0.0, le=100.0)
    total_cost: float = Field(..., ge=0.0)
    algorithm: RoutingAlgorithm = Field(...)
    recommended_vehicle: RecommendedVehicleType = Field(...)
    vehicle_rationale: str = Field(..., min_length=1)
    recalculated: bool = Field(default=False)
    fallback_airdrop_used: bool = Field(default=False)


def _compute_edge_weight(
    segment: RoadSegment,
    risk: RiskAssessment | None,
    danger_threshold: float,
) -> tuple[float, float]:
    """Compute penalized travel-cost weight and raw travel time in minutes."""
    danger_rate = risk.danger_rate if risk is not None else 0.0
    is_flooded = risk.is_flooded if risk is not None else False

    # Slow down vehicles proportionally under hazard/flood conditions
    speed_factor = max(0.35, 1.0 - (danger_rate / 160.0))
    if is_flooded:
        speed_factor = min(speed_factor, 0.45)

    effective_speed_kmh = max(5.0, segment.base_speed_kmh * speed_factor)
    travel_minutes = (segment.distance_km / effective_speed_kmh) * 60.0

    if danger_rate >= danger_threshold:
        excess = danger_rate - danger_threshold
        danger_penalty = 6.0 + (excess * 0.75)
    else:
        danger_penalty = 1.0 + (danger_rate / 100.0) * 0.5

    return travel_minutes * danger_penalty, travel_minutes


def recommend_vehicle_type(
    max_danger_rate: float,
    has_flooded_segment: bool,
    terrains: list[TerrainType],
    cold_chain: bool = False,
    urgency: UrgencyLevel = "medium",
    ground_route_available: bool = True,
) -> tuple[RecommendedVehicleType, str]:
    """Deterministically recommend the best vehicle type for terrain, hazard, and cold-chain."""
    if not ground_route_available:
        return (
            "drone_airdrop",
            "Ground corridor blocked or severed; drone airdrop required for delivery.",
        )

    if cold_chain and urgency == "critical" and max_danger_rate >= 55.0:
        return (
            "drone_airdrop",
            "Critical cold-chain cargo across high-danger corridor; drone airdrop preserves thermal stability and speed.",
        )

    if max_danger_rate >= 80.0 and urgency in ("high", "critical"):
        return (
            "drone_airdrop",
            "Severe corridor danger with urgent demand; drone airdrop bypasses surface hazards.",
        )

    if has_flooded_segment:
        return (
            "inflatable_boat",
            "Flooded road segment detected along route; inflatable boat required for water traversal.",
        )

    rough_terrains = {"unpaved", "mountain"}
    if any(terrain in rough_terrains for terrain in terrains) or max_danger_rate >= 35.0:
        return (
            "4x4_high_clearance",
            "Rough terrain or elevated hazard severity; 4x4 high-clearance vehicle recommended.",
        )

    return (
        "standard_truck",
        "Passable low-danger paved corridor; standard truck provides maximum payload efficiency.",
    )


def build_road_graph(
    nodes: list[LocationNode],
    segments: list[RoadSegment],
    segment_risks: dict[str, RiskAssessment] | None = None,
    danger_threshold: float = 70.0,
    hard_block_threshold: float = 90.0,
) -> nx.DiGraph:
    """Build a NetworkX directed road graph, blocking or penalizing dangerous edges."""
    graph = nx.DiGraph()
    for node in nodes:
        graph.add_node(node.id, node=node)

    risks = segment_risks or {}
    for segment in segments:
        risk = risks.get(segment.id)
        if risk is not None and (risk.is_blocked or risk.danger_rate >= hard_block_threshold):
            continue

        weight, travel_minutes = _compute_edge_weight(segment, risk, danger_threshold)
        danger_rate = risk.danger_rate if risk is not None else 0.0
        is_flooded = risk.is_flooded if risk is not None else False

        edge_attrs = {
            "segment_id": segment.id,
            "segment": segment,
            "weight": weight,
            "travel_minutes": travel_minutes,
            "distance_km": segment.distance_km,
            "danger_rate": danger_rate,
            "is_flooded": is_flooded,
            "terrain": segment.terrain,
        }

        directions = [(segment.from_node_id, segment.to_node_id)]
        if segment.bidirectional:
            directions.append((segment.to_node_id, segment.from_node_id))

        for u, v in directions:
            if u not in graph or v not in graph:
                continue
            existing = graph.get_edge_data(u, v)
            if existing is None or weight < existing["weight"]:
                graph.add_edge(u, v, **edge_attrs)

    return graph


def _admissible_astar_heuristic(
    graph: nx.DiGraph,
    destination_node_id: str,
) -> tuple[dict[str, LocationNode], float]:
    """Precompute node map and maximum implied km/min speed for an admissible A* heuristic."""
    node_map: dict[str, LocationNode] = {
        nid: data["node"] for nid, data in graph.nodes(data=True) if "node" in data
    }
    max_km_per_min = 0.0
    for u, v, data in graph.edges(data=True):
        node_u = node_map.get(u)
        node_v = node_map.get(v)
        if node_u is None or node_v is None:
            continue
        direct_km = haversine_km(node_u.gps, node_v.gps)
        edge_weight = max(1e-6, float(data["weight"]))
        max_km_per_min = max(max_km_per_min, direct_km / edge_weight)

    return node_map, max_km_per_min


def compute_route(
    origin_node_id: str,
    destination_node_id: str,
    nodes: list[LocationNode],
    segments: list[RoadSegment],
    segment_risks: dict[str, RiskAssessment] | None = None,
    algorithm: RoutingAlgorithm = "astar",
    danger_threshold: float = 70.0,
    hard_block_threshold: float = 90.0,
    cold_chain: bool = False,
    urgency: UrgencyLevel = "medium",
    allow_airdrop_fallback: bool = True,
    drone_speed_kmh: float = 80.0,
) -> RoutePlan:
    """Compute the safest, fastest route using Dijkstra or A* and recommend a vehicle."""
    node_lookup = {n.id: n for n in nodes}
    if origin_node_id not in node_lookup:
        raise ValueError(f"Unknown origin_node_id: {origin_node_id}")
    if destination_node_id not in node_lookup:
        raise ValueError(f"Unknown destination_node_id: {destination_node_id}")

    if origin_node_id == destination_node_id:
        vehicle, rationale = recommend_vehicle_type(
            max_danger_rate=0.0,
            has_flooded_segment=False,
            terrains=[],
            cold_chain=cold_chain,
            urgency=urgency,
            ground_route_available=True,
        )
        return RoutePlan(
            origin_node_id=origin_node_id,
            destination_node_id=destination_node_id,
            node_path=[origin_node_id],
            segment_ids=[],
            total_distance_km=0.0,
            estimated_time_minutes=0.0,
            max_segment_danger_rate=0.0,
            average_danger_rate=0.0,
            total_cost=0.0,
            algorithm=algorithm,
            recommended_vehicle=vehicle,
            vehicle_rationale=rationale,
        )

    graph = build_road_graph(
        nodes=nodes,
        segments=segments,
        segment_risks=segment_risks,
        danger_threshold=danger_threshold,
        hard_block_threshold=hard_block_threshold,
    )

    node_path: list[str] | None = None
    try:
        if algorithm == "astar":
            node_map, max_km_per_min = _admissible_astar_heuristic(graph, destination_node_id)
            dest_node = node_map.get(destination_node_id)

            def _heuristic(u: str, v: str) -> float:
                if dest_node is None or max_km_per_min <= 0.0:
                    return 0.0
                node_u = node_map.get(u)
                node_v = node_map.get(v)
                if node_u is None or node_v is None:
                    return 0.0
                return haversine_km(node_u.gps, node_v.gps) / max_km_per_min

            node_path = nx.astar_path(
                graph,
                origin_node_id,
                destination_node_id,
                heuristic=_heuristic,
                weight="weight",
            )
        else:
            node_path = nx.dijkstra_path(
                graph,
                origin_node_id,
                destination_node_id,
                weight="weight",
            )
    except nx.NetworkXNoPath:
        node_path = None

    if node_path is None:
        if not allow_airdrop_fallback:
            raise NoSafeRouteError(
                f"No passable ground route from {origin_node_id} to {destination_node_id}"
            )
        direct_km = round(
            haversine_km(
                node_lookup[origin_node_id].gps,
                node_lookup[destination_node_id].gps,
            ),
            2,
        )
        airdrop_minutes = round((direct_km / max(10.0, drone_speed_kmh)) * 60.0, 2)
        vehicle, rationale = recommend_vehicle_type(
            max_danger_rate=100.0,
            has_flooded_segment=False,
            terrains=[],
            cold_chain=cold_chain,
            urgency=urgency,
            ground_route_available=False,
        )
        return RoutePlan(
            origin_node_id=origin_node_id,
            destination_node_id=destination_node_id,
            node_path=[origin_node_id, destination_node_id],
            segment_ids=[],
            total_distance_km=direct_km,
            estimated_time_minutes=airdrop_minutes,
            max_segment_danger_rate=100.0,
            average_danger_rate=100.0,
            total_cost=airdrop_minutes,
            algorithm=algorithm,
            recommended_vehicle=vehicle,
            vehicle_rationale=rationale,
            fallback_airdrop_used=True,
        )

    segment_ids: list[str] = []
    terrains: list[TerrainType] = []
    danger_rates: list[float] = []
    total_distance_km = 0.0
    total_minutes = 0.0
    total_cost = 0.0
    has_flooded = False

    for u, v in zip(node_path, node_path[1:]):
        edge = graph[u][v]
        segment_ids.append(edge["segment_id"])
        terrains.append(edge["terrain"])
        danger_rates.append(float(edge["danger_rate"]))
        total_distance_km += float(edge["distance_km"])
        total_minutes += float(edge["travel_minutes"])
        total_cost += float(edge["weight"])
        if edge["is_flooded"]:
            has_flooded = True

    max_danger = max(danger_rates) if danger_rates else 0.0
    avg_danger = sum(danger_rates) / len(danger_rates) if danger_rates else 0.0
    vehicle, rationale = recommend_vehicle_type(
        max_danger_rate=max_danger,
        has_flooded_segment=has_flooded,
        terrains=terrains,
        cold_chain=cold_chain,
        urgency=urgency,
        ground_route_available=True,
    )

    return RoutePlan(
        origin_node_id=origin_node_id,
        destination_node_id=destination_node_id,
        node_path=node_path,
        segment_ids=segment_ids,
        total_distance_km=round(total_distance_km, 2),
        estimated_time_minutes=round(total_minutes, 2),
        max_segment_danger_rate=round(max_danger, 2),
        average_danger_rate=round(avg_danger, 2),
        total_cost=round(total_cost, 2),
        algorithm=algorithm,
        recommended_vehicle=vehicle,
        vehicle_rationale=rationale,
    )


def route_requires_recalculation(
    current_route: RoutePlan,
    segment_risks: dict[str, RiskAssessment],
    danger_threshold: float = 70.0,
    hard_block_threshold: float = 90.0,
) -> bool:
    """Return True if any segment on current_route became blocked or exceeded danger_threshold."""
    if current_route.fallback_airdrop_used:
        return False

    for seg_id in current_route.segment_ids:
        risk = segment_risks.get(seg_id)
        if risk is None:
            continue
        if risk.is_blocked or risk.danger_rate >= hard_block_threshold:
            return True
        if risk.danger_rate >= danger_threshold:
            return True
    return False


def monitor_and_recalculate_route(
    current_route: RoutePlan,
    nodes: list[LocationNode],
    segments: list[RoadSegment],
    updated_segment_risks: dict[str, RiskAssessment],
    danger_threshold: float = 70.0,
    hard_block_threshold: float = 90.0,
    cold_chain: bool = False,
    urgency: UrgencyLevel = "medium",
    allow_airdrop_fallback: bool = True,
) -> RoutePlan:
    """Automatically recalculate the route if the current route becomes dangerous or blocked."""
    if not route_requires_recalculation(
        current_route=current_route,
        segment_risks=updated_segment_risks,
        danger_threshold=danger_threshold,
        hard_block_threshold=hard_block_threshold,
    ):
        return current_route

    new_route = compute_route(
        origin_node_id=current_route.origin_node_id,
        destination_node_id=current_route.destination_node_id,
        nodes=nodes,
        segments=segments,
        segment_risks=updated_segment_risks,
        algorithm=current_route.algorithm,
        danger_threshold=danger_threshold,
        hard_block_threshold=hard_block_threshold,
        cold_chain=cold_chain,
        urgency=urgency,
        allow_airdrop_fallback=allow_airdrop_fallback,
    )
    return new_route.model_copy(update={"recalculated": True})
