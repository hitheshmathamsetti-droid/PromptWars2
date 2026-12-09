"""Autonomous Coordinator & HQ Assistant AI agent with HITL gating and trace logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from pydantic import Field

from app.agents.base import GeminiAgentClient, build_log_entry
from app.agents.inventory_agent import InventoryAgent, InventoryPlanResult
from app.agents.routing_agent import OrderDispatchPlan, RoutingAgent, RoutingAgentResult
from app.agents.safety_agent import SafetyActionResult, SafetyAgent
from app.agents.weather_agent import WeatherAgent, WeatherMonitorResult
from app.engines.demand_engine import CampDemandInput, SupplyBurnRates
from app.engines.risk_engine import FieldReport, RoadSegment, WeatherCondition
from app.engines.routing_engine import RoutePlan, RoutingAlgorithm
from app.models.schemas import (
    AgentLogEntry,
    HazardZone,
    LocationNode,
    ReliefOrder,
    RescueTeam,
    SOSAlert,
    StrictSchema,
    SupplyItem,
)

HITL_DANGER_THRESHOLD = 75.0

COORDINATOR_SYSTEM_INSTRUCTION = (
    "You are the Autonomous Relief Coordinator & HQ Assistant.\n"
    "Given summaries from the Weather, Inventory, Routing, and Safety agents—or a "
    "natural-language question from an HQ Commander—produce a unified dispatch decision "
    "and human-readable briefing.\n"
    "Rules:\n"
    "If danger_rate > 75 or supplies must be split between two critical camps, set "
    "requires_human_approval: true (HITL safety check).\n"
    'Otherwise set requires_human_approval: false and status: "AUTO_DISPATCHED".\n'
    "Return ONLY valid JSON with: decision_summary, requires_human_approval, "
    "agent_negotiation_log (3-5 short bullet strings showing how agents agreed), and assistant_reply."
)


class CoordinatorLLMOutput(StrictSchema):
    """Exact Interactions API structured JSON output for CoordinatorAgent."""

    decision_summary: str = Field(..., min_length=1)
    requires_human_approval: bool
    status: str = Field(default="AUTO_DISPATCHED", min_length=1)
    agent_negotiation_log: list[str] = Field(default_factory=list)
    assistant_reply: str = Field(..., min_length=1)


class CoordinatorBriefing(StrictSchema):
    """Unified briefing derived from CoordinatorLLMOutput and deterministic HITL state."""

    cycle_status: str = Field(..., min_length=1)
    hitl_required_order_ids: list[str] = Field(default_factory=list)
    dispatched_order_ids: list[str] = Field(default_factory=list)
    executive_summary: str = Field(..., min_length=1)
    next_actions: list[str] = Field(default_factory=list)


class CoordinationCycleResult(StrictSchema):
    """Full state snapshot and AgentLogEntry negotiation trace for one coordination cycle."""

    safety_result: SafetyActionResult
    weather_result: WeatherMonitorResult
    inventory_result: InventoryPlanResult | None = None
    routing_result: RoutingAgentResult
    hitl_pending_order_ids: list[str] = Field(default_factory=list)
    approved_dispatch_order_ids: list[str] = Field(default_factory=list)
    llm_output: CoordinatorLLMOutput
    briefing: CoordinatorBriefing
    negotiation_trace: list[AgentLogEntry] = Field(default_factory=list)
    used_fallback: bool


class CoordinatorAgent:
    """Orchestrates all 4 specialized agents, HITL safety gating, and shared trace logs."""

    name = "HQCoordinatorAgent"

    def __init__(
        self,
        llm_client: GeminiAgentClient | None = None,
        safety_agent: SafetyAgent | None = None,
        weather_agent: WeatherAgent | None = None,
        inventory_agent: InventoryAgent | None = None,
        routing_agent: RoutingAgent | None = None,
    ) -> None:
        self.llm_client = llm_client or GeminiAgentClient()
        self.safety_agent = safety_agent or SafetyAgent(llm_client=self.llm_client)
        self.weather_agent = weather_agent or WeatherAgent(llm_client=self.llm_client)
        self.inventory_agent = inventory_agent or InventoryAgent(llm_client=self.llm_client)
        self.routing_agent = routing_agent or RoutingAgent(llm_client=self.llm_client)

    def run_cycle(
        self,
        weather: WeatherCondition,
        nodes: list[LocationNode],
        segments: list[RoadSegment],
        hazards: list[HazardZone],
        teams: list[RescueTeam],
        camps: list[CampDemandInput] | None = None,
        inventory: list[SupplyItem] | None = None,
        existing_orders: list[ReliefOrder] | None = None,
        sos_alerts: list[SOSAlert] | None = None,
        field_reports: list[FieldReport] | None = None,
        active_routes: dict[str, RoutePlan] | None = None,
        approved_order_ids: set[str] | None = None,
        hitl_danger_threshold: float = HITL_DANGER_THRESHOLD,
        stall_timeout_minutes: float = 10.0,
        algorithm: RoutingAlgorithm = "astar",
        rates: SupplyBurnRates | None = None,
        reference_time: datetime | None = None,
    ) -> CoordinationCycleResult:
        """Execute a complete multi-agent negotiation cycle with HITL gating."""
        now = reference_time or datetime.now(timezone.utc)
        approved_ids = set(approved_order_ids or set())
        trace: list[AgentLogEntry] = []

        trace.append(
            build_log_entry(
                agent_name=self.name,
                agent_role="coordinator",
                action="start_coordination_cycle",
                level="info",
                summary=(
                    f"Initiated coordination cycle across {len(nodes)} node(s), "
                    f"{len(segments)} segment(s), {len(teams)} team(s), and "
                    f"{len(sos_alerts or [])} SOS alert(s)."
                ),
                payload={
                    "hitl_danger_threshold": hitl_danger_threshold,
                    "stall_timeout_minutes": stall_timeout_minutes,
                },
            )
        )

        # Step 1: SafetyAgent (1-tap SOS alerts + stalled-team watchdog)
        safety_result = self.safety_agent.run(
            sos_alerts=sos_alerts or [],
            teams=teams,
            orders=existing_orders or [],
            hazards=hazards,
            segments=segments,
            stall_timeout_minutes=stall_timeout_minutes,
            reference_time=now,
        )
        trace.append(safety_result.log_entry)

        combined_hazards = safety_result.new_or_updated_hazards
        combined_reports = list(field_reports or []) + safety_result.generated_block_reports

        # Step 2: WeatherAgent (weather + hazards + field reports -> 0-100 danger_rate)
        weather_result = self.weather_agent.run(
            weather=weather,
            hazards=combined_hazards,
            segments=segments,
            zones=nodes,
            field_reports=combined_reports,
        )
        trace.append(weather_result.log_entry)

        # Step 3: InventoryAgent
        inventory_result: InventoryPlanResult | None = None
        orders_for_routing = list(safety_result.reassigned_orders)

        if camps:
            enriched_camps: list[CampDemandInput] = []
            for camp in camps:
                zone_risk = weather_result.network_risk.zone_risks.get(camp.camp_id)
                updated_danger = (
                    max(camp.danger_rate, zone_risk.danger_rate)
                    if zone_risk is not None
                    else camp.danger_rate
                )
                enriched_camps.append(camp.model_copy(update={"danger_rate": updated_danger}))

            inventory_result = self.inventory_agent.run(
                camps=enriched_camps,
                nodes=nodes,
                inventory=inventory or [],
                rates=rates,
            )
            trace.append(inventory_result.log_entry)
            orders_for_routing.extend(inventory_result.relief_orders)

        # Step 4: RoutingAgent
        routing_result = self.routing_agent.run(
            orders=orders_for_routing,
            teams=safety_result.updated_teams,
            nodes=nodes,
            segments=segments,
            segment_risks=weather_result.network_risk.segment_risks,
            active_routes=active_routes,
            algorithm=algorithm,
            danger_threshold=weather_result.decision.recommended_danger_threshold,
            hitl_danger_threshold=hitl_danger_threshold,
            approved_order_ids=approved_ids,
        )
        trace.append(routing_result.log_entry)

        # Step 5: Coordinator HITL Enforcement (danger_rate > 75)
        hitl_pending_ids, approved_dispatch_ids, updated_plans = self._enforce_hitl_gate(
            plans=routing_result.dispatch_plans,
            orders=routing_result.updated_orders,
            teams=routing_result.updated_teams,
            zone_risks=weather_result.network_risk.zone_risks,
            approved_ids=approved_ids,
            hitl_danger_threshold=hitl_danger_threshold,
        )
        routing_result = routing_result.model_copy(update={"dispatch_plans": updated_plans})

        if hitl_pending_ids:
            trace.append(
                build_log_entry(
                    agent_name=self.name,
                    agent_role="coordinator",
                    action="enforce_hitl_approval_gate",
                    level="warning",
                    summary=(
                        f"Held {len(hitl_pending_ids)} high-risk dispatch order(s) for Human-in-the-Loop "
                        f"approval (danger_rate > {hitl_danger_threshold}): {', '.join(hitl_pending_ids)}."
                    ),
                    related_entity_ids=hitl_pending_ids,
                    payload={
                        "hitl_pending_count": len(hitl_pending_ids),
                        "hitl_danger_threshold": hitl_danger_threshold,
                    },
                )
            )

        # Step 6: Coordinator unified decision & briefing via Interactions API + fallback
        def _fallback_llm() -> CoordinatorLLMOutput:
            return self._deterministic_llm_output(
                safety_result=safety_result,
                weather_result=weather_result,
                inventory_result=inventory_result,
                routing_result=routing_result,
                hitl_pending_ids=hitl_pending_ids,
                approved_dispatch_ids=approved_dispatch_ids,
                hitl_danger_threshold=hitl_danger_threshold,
            )

        compact_summary = {
            "weather_summary": weather_result.llm_output.model_dump(mode="json"),
            "safety_summary": safety_result.llm_output.model_dump(mode="json"),
            "inventory_summary": (
                inventory_result.llm_output.model_dump(mode="json") if inventory_result else None
            ),
            "routing_summary": routing_result.llm_output.model_dump(mode="json"),
            "hitl_pending_order_ids": hitl_pending_ids,
            "approved_dispatch_order_ids": approved_dispatch_ids,
        }
        prompt = (
            "Synthesize the 4 agent outputs into a unified coordination decision and briefing:\n"
            f"{json.dumps(compact_summary, indent=2)}"
        )

        llm_output, used_fallback, _ = self.llm_client.generate_structured(
            prompt=prompt,
            system_instruction=COORDINATOR_SYSTEM_INSTRUCTION,
            response_schema=CoordinatorLLMOutput,
            fallback_fn=_fallback_llm,
        )

        requires_hitl = bool(hitl_pending_ids) or llm_output.requires_human_approval
        cycle_status = "HITL_APPROVAL_REQUIRED" if hitl_pending_ids else "AUTO_DISPATCHED"
        llm_output = llm_output.model_copy(
            update={
                "requires_human_approval": requires_hitl,
                "status": cycle_status,
            }
        )

        briefing = CoordinatorBriefing(
            cycle_status=cycle_status,
            hitl_required_order_ids=hitl_pending_ids,
            dispatched_order_ids=approved_dispatch_ids,
            executive_summary=llm_output.decision_summary,
            next_actions=llm_output.agent_negotiation_log or [llm_output.assistant_reply],
        )

        trace.append(
            build_log_entry(
                agent_name=self.name,
                agent_role="coordinator",
                action="complete_coordination_cycle",
                level="info",
                summary=briefing.executive_summary,
                related_entity_ids=hitl_pending_ids + approved_dispatch_ids,
                payload={
                    "trace_steps": len(trace) + 1,
                    "dispatched_count": len(approved_dispatch_ids),
                    "hitl_pending_count": len(hitl_pending_ids),
                    "requires_human_approval": requires_hitl,
                    "used_fallback": used_fallback,
                },
            )
        )

        return CoordinationCycleResult(
            safety_result=safety_result,
            weather_result=weather_result,
            inventory_result=inventory_result,
            routing_result=routing_result,
            hitl_pending_order_ids=hitl_pending_ids,
            approved_dispatch_order_ids=approved_dispatch_ids,
            llm_output=llm_output,
            briefing=briefing,
            negotiation_trace=trace,
            used_fallback=used_fallback,
        )

    @staticmethod
    def approve_hitl_dispatch(
        cycle_result: CoordinationCycleResult,
        order_id: str,
        approver_id: str,
    ) -> CoordinationCycleResult:
        """Grant Human-in-the-Loop approval for a held high-risk dispatch order."""
        updated = cycle_result.model_copy(deep=True)
        now = datetime.now(timezone.utc)

        if order_id in updated.hitl_pending_order_ids:
            updated.hitl_pending_order_ids.remove(order_id)
        if order_id not in updated.approved_dispatch_order_ids:
            updated.approved_dispatch_order_ids.append(order_id)

        for plan in updated.routing_result.dispatch_plans:
            if plan.order_id == order_id:
                plan.hitl_approved = True

        for order in updated.routing_result.updated_orders:
            if order.id == order_id:
                order.status = "dispatched"
                order.updated_at = now
                order.notes = f"HITL approved by {approver_id} at {now.isoformat()}."
                if order.assigned_team_id:
                    for team in updated.routing_result.updated_teams:
                        if team.id == order.assigned_team_id:
                            team.status = "en_route"
                            team.assigned_order_id = order.id
                            team.updated_at = now

        updated.negotiation_trace.append(
            build_log_entry(
                agent_name="HQCoordinatorAgent",
                agent_role="coordinator",
                action="hitl_dispatch_approved",
                level="info",
                summary=f"Human operator {approver_id} approved high-risk dispatch {order_id}.",
                related_entity_ids=[order_id, approver_id],
                payload={"order_id": order_id, "approver_id": approver_id},
            )
        )
        return updated

    @staticmethod
    def _enforce_hitl_gate(
        plans: list[OrderDispatchPlan],
        orders: list[ReliefOrder],
        teams: list[RescueTeam],
        zone_risks: dict,
        approved_ids: set[str],
        hitl_danger_threshold: float,
    ) -> tuple[list[str], list[str], list[OrderDispatchPlan]]:
        """Hold any order whose route or destination zone danger exceeds hitl_danger_threshold."""
        order_map = {o.id: o for o in orders}
        team_map = {t.id: t for t in teams}
        hitl_pending: list[str] = []
        dispatched: list[str] = []
        updated_plans: list[OrderDispatchPlan] = []

        for plan in plans:
            order = order_map.get(plan.order_id)
            dest_risk = zone_risks.get(order.destination_node_id) if order else None
            dest_danger = dest_risk.danger_rate if dest_risk is not None else 0.0
            effective_danger = max(plan.route.max_segment_danger_rate, dest_danger)

            requires_hitl = effective_danger > hitl_danger_threshold
            hitl_approved = (not requires_hitl) or (plan.order_id in approved_ids)

            if requires_hitl and not hitl_approved:
                hitl_pending.append(plan.order_id)
                if order is not None:
                    order.status = "pending"
                    order.notes = (
                        f"HITL approval required: danger_rate={effective_danger:.1f} > {hitl_danger_threshold:.1f}."
                    )
                    if order.assigned_team_id and order.assigned_team_id in team_map:
                        team = team_map[order.assigned_team_id]
                        if team.assigned_order_id == order.id:
                            team.status = "available"
                            team.assigned_order_id = None
            else:
                if order is not None and order.assigned_team_id is not None:
                    dispatched.append(plan.order_id)

            updated_plans.append(
                plan.model_copy(
                    update={
                        "requires_hitl_approval": requires_hitl,
                        "hitl_approved": hitl_approved,
                    }
                )
            )

        return hitl_pending, dispatched, updated_plans

    @staticmethod
    def _deterministic_llm_output(
        safety_result: SafetyActionResult,
        weather_result: WeatherMonitorResult,
        inventory_result: InventoryPlanResult | None,
        routing_result: RoutingAgentResult,
        hitl_pending_ids: list[str],
        approved_dispatch_ids: list[str],
        hitl_danger_threshold: float,
    ) -> CoordinatorLLMOutput:
        """Rule-based fallback producing CoordinatorLLMOutput."""
        requires_hitl = len(hitl_pending_ids) > 0
        status = "HITL_APPROVAL_REQUIRED" if requires_hitl else "AUTO_DISPATCHED"
        orders_created = len(inventory_result.relief_orders) if inventory_result else 0

        negotiation_log = [
            f"SafetyAgent: {len(safety_result.hq_pins)} HQ incident(s), {len(safety_result.stalled_team_ids)} stalled team(s).",
            f"WeatherAgent: Peak zone {weather_result.llm_output.zone_id} at {weather_result.llm_output.danger_rate}% ({weather_result.llm_output.severity}).",
            f"InventoryAgent: Prepared {orders_created} relief order(s) (shortage_alert={inventory_result.llm_output.shortage_alert if inventory_result else False}).",
            f"RoutingAgent: Assigned {len(routing_result.dispatch_plans)} route(s) ({len(routing_result.decision.rerouted_order_ids)} rerouted).",
        ]
        if requires_hitl:
            negotiation_log.append(
                f"Coordinator HITL Gate: Held {len(hitl_pending_ids)} order(s) exceeding danger_rate > {hitl_danger_threshold}."
            )

        summary = (
            f"Cycle complete ({status}): {len(approved_dispatch_ids)} auto-dispatched, "
            f"{len(hitl_pending_ids)} held for HITL approval."
        )
        reply = (
            f"HQ Briefing: {summary} "
            + (
                f"Please review HITL order(s): {', '.join(hitl_pending_ids)}."
                if requires_hitl
                else "All dispatches cleared autonomously."
            )
        )
        return CoordinatorLLMOutput(
            decision_summary=summary,
            requires_human_approval=requires_hitl,
            status=status,
            agent_negotiation_log=negotiation_log,
            assistant_reply=reply,
        )
