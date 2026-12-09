"""Routing & fleet AI agent with Gemini Interactions API and dynamic rerouting."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from pydantic import Field

from app.agents.base import GeminiAgentClient, build_log_entry
from app.engines.risk_engine import RiskAssessment, RoadSegment, haversine_km
from app.engines.routing_engine import (
    RecommendedVehicleType,
    RoutePlan,
    RoutingAlgorithm,
    compute_route,
    monitor_and_recalculate_route,
)
from app.models.schemas import (
    AgentLogEntry,
    LocationNode,
    ReliefOrder,
    RescueTeam,
    StrictSchema,
)

ROUTING_SYSTEM_INSTRUCTION = (
    "You are the Routing & Fleet Agent.\n"
    "Given candidate routes with their danger_rate, road condition, distance, and whether the "
    "cargo is cold_chain_urgent (e.g., insulin/blood), do two things:\n\n"
    "Select the safest viable route (reject any route with danger_rate >= 75 unless no alternative "
    "exists). If the current route became dangerous, explicitly flag rerouted: true.\n\n"
    "Recommend the exact vehicle_type (standard_truck, 4x4_high_clearance, inflatable_boat, or drone_airdrop).\n"
    "Return ONLY valid JSON with: selected_route_id, rerouted, vehicle_type, estimated_eta_min, and justification."
)

_VEHICLE_COMPATIBILITY: dict[RecommendedVehicleType, set[str]] = {
    "standard_truck": {"standard_truck", "truck", "van", "4x4_high_clearance"},
    "4x4_high_clearance": {"4x4_high_clearance", "ambulance", "truck"},
    "inflatable_boat": {"inflatable_boat", "boat", "helicopter"},
    "drone_airdrop": {"drone_airdrop", "drone", "helicopter"},
}


class RoutingLLMOutput(StrictSchema):
    """Exact Interactions API structured JSON output for RoutingAgent."""

    selected_route_id: str = Field(..., min_length=1)
    rerouted: bool
    vehicle_type: RecommendedVehicleType
    estimated_eta_min: float = Field(..., ge=0.0)
    justification: str = Field(..., min_length=1)


class RoutingDecisionSummary(StrictSchema):
    """Summary routing decision across active orders."""

    dispatch_decisions: list[str] = Field(default_factory=list)
    rerouted_order_ids: list[str] = Field(default_factory=list)
    recommended_vehicles: dict[str, RecommendedVehicleType] = Field(default_factory=dict)
    advisory: str = Field(..., min_length=1)


class OrderDispatchPlan(StrictSchema):
    """Route, vehicle recommendation, team assignment, and HITL flag for one ReliefOrder."""

    order_id: str = Field(..., min_length=1)
    assigned_team_id: str | None = None
    route: RoutePlan
    recommended_vehicle: RecommendedVehicleType
    requires_hitl_approval: bool
    hitl_approved: bool = False
    rerouted: bool = False


class RoutingAgentResult(StrictSchema):
    """Complete output of RoutingAgent across active and pending orders."""

    dispatch_plans: list[OrderDispatchPlan]
    updated_orders: list[ReliefOrder]
    updated_teams: list[RescueTeam]
    active_routes: dict[str, RoutePlan]
    llm_output: RoutingLLMOutput
    decision: RoutingDecisionSummary
    used_fallback: bool
    fallback_reason: str | None = None
    log_entry: AgentLogEntry


class RoutingAgent:
    """Assigns rescue teams, recommends vehicle types, and triggers dynamic rerouting."""

    name = "RoutingDispatchAgent"

    def __init__(self, llm_client: GeminiAgentClient | None = None) -> None:
        self.llm_client = llm_client or GeminiAgentClient()

    def run(
        self,
        orders: list[ReliefOrder],
        teams: list[RescueTeam],
        nodes: list[LocationNode],
        segments: list[RoadSegment],
        segment_risks: dict[str, RiskAssessment],
        active_routes: dict[str, RoutePlan] | None = None,
        algorithm: RoutingAlgorithm = "astar",
        danger_threshold: float = 70.0,
        hard_block_threshold: float = 90.0,
        hitl_danger_threshold: float = 75.0,
        approved_order_ids: set[str] | None = None,
    ) -> RoutingAgentResult:
        """Compute or recalculate routes, assign vehicles, and flag high-risk HITL dispatches."""
        node_lookup = {n.id: n for n in nodes}
        updated_orders = [o.model_copy(deep=True) for o in orders]
        updated_teams = [t.model_copy(deep=True) for t in teams]
        routes_map = dict(active_routes or {})
        approved_ids = approved_order_ids or set()
        now = datetime.now(timezone.utc)

        dispatch_plans: list[OrderDispatchPlan] = []
        rerouted_ids: list[str] = []

        for order in updated_orders:
            if order.status in ("delivered", "cancelled"):
                continue

            cold_chain = any(item.cold_chain for item in order.items)
            existing_route = routes_map.get(order.id)

            if existing_route is not None:
                route = monitor_and_recalculate_route(
                    current_route=existing_route,
                    nodes=nodes,
                    segments=segments,
                    updated_segment_risks=segment_risks,
                    danger_threshold=danger_threshold,
                    hard_block_threshold=hard_block_threshold,
                    cold_chain=cold_chain,
                    urgency=order.priority,
                    allow_airdrop_fallback=True,
                )
            else:
                route = compute_route(
                    origin_node_id=order.origin_node_id,
                    destination_node_id=order.destination_node_id,
                    nodes=nodes,
                    segments=segments,
                    segment_risks=segment_risks,
                    algorithm=algorithm,
                    danger_threshold=danger_threshold,
                    hard_block_threshold=hard_block_threshold,
                    cold_chain=cold_chain,
                    urgency=order.priority,
                    allow_airdrop_fallback=True,
                )

            routes_map[order.id] = route
            if route.recalculated:
                rerouted_ids.append(order.id)

            requires_hitl = route.max_segment_danger_rate > hitl_danger_threshold
            hitl_approved = (not requires_hitl) or (order.id in approved_ids)

            assigned_team = self._find_or_keep_team(
                order=order,
                teams=updated_teams,
                origin_node=node_lookup.get(order.origin_node_id),
                recommended_vehicle=route.recommended_vehicle,
                cold_chain=cold_chain,
            )

            if hitl_approved and assigned_team is not None:
                order.assigned_team_id = assigned_team.id
                if order.status in ("pending", "approved"):
                    order.status = "dispatched"
                assigned_team.status = "en_route"
                assigned_team.assigned_order_id = order.id
                assigned_team.updated_at = now
            elif requires_hitl and not hitl_approved:
                order.status = "pending"
                order.notes = (
                    f"HITL approval required (route max danger {route.max_segment_danger_rate} > {hitl_danger_threshold})."
                )
            order.updated_at = now

            dispatch_plans.append(
                OrderDispatchPlan(
                    order_id=order.id,
                    assigned_team_id=assigned_team.id if assigned_team else order.assigned_team_id,
                    route=route,
                    recommended_vehicle=route.recommended_vehicle,
                    requires_hitl_approval=requires_hitl,
                    hitl_approved=hitl_approved,
                    rerouted=route.recalculated,
                )
            )

        def _fallback_llm() -> RoutingLLMOutput:
            return self._deterministic_llm_output(dispatch_plans)

        compact_payload = {
            "candidate_routes": [
                {
                    "route_id": f"{p.order_id}:{'->'.join(p.route.node_path)}",
                    "order_id": p.order_id,
                    "danger_rate": p.route.max_segment_danger_rate,
                    "distance_km": p.route.total_distance_km,
                    "eta_min": p.route.estimated_time_minutes,
                    "rerouted": p.rerouted,
                    "vehicle_type": p.recommended_vehicle,
                    "cold_chain_urgent": any(
                        i.cold_chain for o in updated_orders if o.id == p.order_id for i in o.items
                    ),
                }
                for p in dispatch_plans
            ]
        }
        prompt = (
            "Select the safest viable route and recommend vehicle_type:\n"
            f"{json.dumps(compact_payload, indent=2)}"
        )

        llm_output, used_fallback, fallback_reason = self.llm_client.generate_structured(
            prompt=prompt,
            system_instruction=ROUTING_SYSTEM_INSTRUCTION,
            response_schema=RoutingLLMOutput,
            fallback_fn=_fallback_llm,
        )

        decision = self._deterministic_decision(dispatch_plans, rerouted_ids, llm_output)

        hitl_holds = sum(
            1 for p in dispatch_plans if p.requires_hitl_approval and not p.hitl_approved
        )
        log_entry = build_log_entry(
            agent_name=self.name,
            agent_role="routing",
            action="compute_routes_and_assign_vehicles",
            level="warning" if (rerouted_ids or hitl_holds) else "info",
            summary=decision.advisory,
            related_entity_ids=[p.order_id for p in dispatch_plans],
            payload={
                "selected_route_id": llm_output.selected_route_id,
                "vehicle_type": llm_output.vehicle_type,
                "rerouted_flag": llm_output.rerouted,
                "orders_routed": len(dispatch_plans),
                "rerouted_count": len(rerouted_ids),
                "hitl_holds": hitl_holds,
                "used_fallback": used_fallback,
            },
        )

        return RoutingAgentResult(
            dispatch_plans=dispatch_plans,
            updated_orders=updated_orders,
            updated_teams=updated_teams,
            active_routes=routes_map,
            llm_output=llm_output,
            decision=decision,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            log_entry=log_entry,
        )

    @staticmethod
    def _find_or_keep_team(
        order: ReliefOrder,
        teams: list[RescueTeam],
        origin_node: LocationNode | None,
        recommended_vehicle: RecommendedVehicleType,
        cold_chain: bool,
    ) -> RescueTeam | None:
        """Keep currently assigned active team or select best available matching team."""
        if order.assigned_team_id:
            for team in teams:
                if team.id == order.assigned_team_id and team.status != "offline":
                    return team

        available = [t for t in teams if t.status == "available"]
        if not available:
            return None

        compatible_types = _VEHICLE_COMPATIBILITY.get(recommended_vehicle, set())
        total_weight_kg = sum(item.quantity * item.unit_weight_kg for item in order.items)

        def _score(team: RescueTeam) -> tuple[int, int, int, float]:
            exact_match = 0 if team.vehicle_type == recommended_vehicle else 1
            family_match = 0 if team.vehicle_type in compatible_types else 1
            cold_ok = 0 if (not cold_chain or team.cold_chain_capable) else 1
            cap_penalty = 0 if team.capacity_kg >= total_weight_kg else 1
            dist_km = (
                haversine_km(team.gps, origin_node.gps)
                if origin_node is not None
                else 0.0
            )
            return (cold_ok, exact_match, family_match + cap_penalty, dist_km)

        return min(available, key=_score)

    @staticmethod
    def _deterministic_llm_output(dispatch_plans: list[OrderDispatchPlan]) -> RoutingLLMOutput:
        """Rule-based fallback producing RoutingLLMOutput."""
        if not dispatch_plans:
            return RoutingLLMOutput(
                selected_route_id="none",
                rerouted=False,
                vehicle_type="standard_truck",
                estimated_eta_min=0.0,
                justification="No active orders require routing.",
            )
        primary = dispatch_plans[0]
        return RoutingLLMOutput(
            selected_route_id=f"{primary.order_id}:{'->'.join(primary.route.node_path)}",
            rerouted=any(p.rerouted for p in dispatch_plans),
            vehicle_type=primary.recommended_vehicle,
            estimated_eta_min=primary.route.estimated_time_minutes,
            justification=primary.route.vehicle_rationale,
        )

    @staticmethod
    def _deterministic_decision(
        dispatch_plans: list[OrderDispatchPlan],
        rerouted_ids: list[str],
        llm_output: RoutingLLMOutput,
    ) -> RoutingDecisionSummary:
        """Build summary RoutingDecisionSummary."""
        decisions = [
            (
                f"Order {p.order_id}: {p.recommended_vehicle} via {' -> '.join(p.route.node_path)} "
                f"(team={p.assigned_team_id or 'unassigned'}, max_danger={p.route.max_segment_danger_rate}, "
                f"hitl={'HOLD' if (p.requires_hitl_approval and not p.hitl_approved) else 'OK'})"
            )
            for p in dispatch_plans
        ]
        recommended_vehicles = {p.order_id: p.recommended_vehicle for p in dispatch_plans}
        advisory = (
            f"Routed {len(dispatch_plans)} order(s) (primary={llm_output.selected_route_id}, "
            f"vehicle={llm_output.vehicle_type}, eta={llm_output.estimated_eta_min}m); "
            f"{len(rerouted_ids)} dynamically rerouted; "
            f"{sum(1 for p in dispatch_plans if p.requires_hitl_approval and not p.hitl_approved)} held for HITL."
        )
        return RoutingDecisionSummary(
            dispatch_decisions=decisions,
            rerouted_order_ids=rerouted_ids,
            recommended_vehicles=recommended_vehicles,
            advisory=advisory,
        )
