"""In-memory platform state, offline-first comms queue, and rate limiter for FastAPI."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import uuid4

from pydantic import Field

from app.agents.base import GeminiAgentClient, build_log_entry
from app.agents.coordinator_agent import CoordinationCycleResult, CoordinatorAgent, CoordinatorBriefing
from app.agents.safety_agent import HQIncidentPin
from app.data.seed_scenario import create_seed_scenario
from app.engines.demand_engine import CampDemandAssessment, CampDemandInput, rank_camps_by_triage
from app.engines.risk_engine import (
    FieldReport,
    FieldReportStatus,
    NetworkRiskReport,
    RoadSegment,
    WeatherCondition,
    assess_network_risk,
)
from app.engines.routing_engine import RoutePlan
from app.models.schemas import (
    AgentLogEntry,
    GPSCoordinate,
    HazardZone,
    LocationNode,
    ReliefOrder,
    RescueTeam,
    SOSAlert,
    StrictSchema,
    SupplyItem,
    UrgencyLevel,
)

CommsMode = Literal["INTERNET", "BLE_MESH_QUEUE", "FM_BROADCAST_RECEIVE_ONLY"]
SimEventType = Literal["flash_flood", "camp_surge", "vehicle_sos", "network_outage"]


class CompactCommsPacket(StrictSchema):
    """Compact offline-first packet queued during BLE Mesh or FM Receive-Only mode."""

    packet_id: str = Field(..., min_length=1)
    packet_type: Literal["sos", "dispatch", "field_report", "hitl", "heartbeat"]
    compact_payload: str = Field(..., min_length=1)
    byte_size: int = Field(..., gt=0)
    queued_under_mode: CommsMode
    created_at: datetime
    synced: bool = False
    synced_at: datetime | None = None


class PlatformStateSnapshot(StrictSchema):
    """Full serializable state snapshot returned by GET /state."""

    scenario_name: str
    comms_mode: CommsMode
    offline_queue: list[CompactCommsPacket]
    weather: WeatherCondition
    nodes: list[LocationNode]
    segments: list[RoadSegment]
    hazards: list[HazardZone]
    teams: list[RescueTeam]
    camps: list[CampDemandInput]
    camp_assessments: list[CampDemandAssessment]
    inventory: list[SupplyItem]
    orders: list[ReliefOrder]
    active_routes: dict[str, RoutePlan]
    sos_alerts: list[SOSAlert]
    hq_pins: list[HQIncidentPin]
    field_reports: list[FieldReport]
    hitl_pending_order_ids: list[str]
    approved_dispatch_order_ids: list[str]
    network_risk: NetworkRiskReport
    last_briefing: CoordinatorBriefing | None = None
    negotiation_trace: list[AgentLogEntry]


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter for SOS and dispatch endpoints."""

    def __init__(self, max_requests: int = 15, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_record(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given rate-limit bucket key."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all recorded rate-limit timestamps."""
        with self._lock:
            self._buckets.clear()


class PlatformStore:
    """Thread-safe live platform state container coordinating agents and offline comms."""

    def __init__(self, llm_client: GeminiAgentClient | None = None) -> None:
        self._lock = threading.RLock()
        self.llm_client = llm_client or GeminiAgentClient()
        self.coordinator = CoordinatorAgent(llm_client=self.llm_client)
        self.reset()

    def reset(self) -> None:
        """Reset all platform state back to the seeded disaster scenario."""
        with self._lock:
            seed = create_seed_scenario()
            self.scenario_name = seed.scenario_name
            self.weather = seed.weather
            self.nodes = seed.nodes
            self.segments = seed.segments
            self.hazards = seed.hazards
            self.teams = seed.teams
            self.camps = seed.camps
            self.inventory = seed.inventory
            self.orders = seed.orders
            self.sos_alerts = seed.sos_alerts
            self.field_reports = seed.field_reports
            self.hq_pins: list[HQIncidentPin] = []
            self.active_routes: dict[str, RoutePlan] = {}
            self.vehicle_progress: dict[str, float] = {}
            self.hitl_pending_order_ids: list[str] = []
            self.approved_dispatch_order_ids: list[str] = []
            self.negotiation_trace: list[AgentLogEntry] = [
                build_log_entry(
                    agent_name="PlatformSystem",
                    agent_role="system",
                    action="initialize_scenario",
                    summary=f"Initialized seeded scenario: {seed.scenario_name}.",
                    payload={"nodes": len(self.nodes), "teams": len(self.teams)},
                )
            ]
            self.last_cycle: CoordinationCycleResult | None = None
            self.last_briefing: CoordinatorBriefing | None = None
            self.comms_mode: CommsMode = "INTERNET"
            self.offline_queue: list[CompactCommsPacket] = []
            self.network_risk = assess_network_risk(
                segments=self.segments,
                zones=self.nodes,
                weather=self.weather,
                hazards=self.hazards,
                field_reports=self.field_reports,
            )

    def snapshot(self) -> PlatformStateSnapshot:
        """Return a consistent snapshot of the current live state."""
        with self._lock:
            self.network_risk = assess_network_risk(
                segments=self.segments,
                zones=self.nodes,
                weather=self.weather,
                hazards=self.hazards,
                field_reports=self.field_reports,
            )
            enriched_camps = [
                camp.model_copy(
                    update={
                        "danger_rate": max(
                            camp.danger_rate,
                            self.network_risk.zone_risks[camp.camp_id].danger_rate
                            if camp.camp_id in self.network_risk.zone_risks
                            else 0.0,
                        )
                    }
                )
                for camp in self.camps
            ]
            camp_assessments = rank_camps_by_triage(enriched_camps)
            return PlatformStateSnapshot(
                scenario_name=self.scenario_name,
                comms_mode=self.comms_mode,
                offline_queue=list(self.offline_queue),
                weather=self.weather,
                nodes=list(self.nodes),
                segments=list(self.segments),
                hazards=list(self.hazards),
                teams=list(self.teams),
                camps=enriched_camps,
                camp_assessments=camp_assessments,
                inventory=list(self.inventory),
                orders=list(self.orders),
                active_routes=dict(self.active_routes),
                sos_alerts=list(self.sos_alerts),
                hq_pins=list(self.hq_pins),
                field_reports=list(self.field_reports),
                hitl_pending_order_ids=list(self.hitl_pending_order_ids),
                approved_dispatch_order_ids=list(self.approved_dispatch_order_ids),
                network_risk=self.network_risk,
                last_briefing=self.last_briefing,
                negotiation_trace=list(self.negotiation_trace),
            )

    def queue_compact_packet(
        self,
        packet_type: Literal["sos", "dispatch", "field_report", "hitl", "heartbeat"],
        compact_payload: str,
    ) -> CompactCommsPacket:
        """Encode and store a compact packet locally when operating in degraded comms mode."""
        packet = CompactCommsPacket(
            packet_id=f"pkt-{uuid4().hex[:8]}",
            packet_type=packet_type,
            compact_payload=compact_payload,
            byte_size=len(compact_payload.encode("utf-8")),
            queued_under_mode=self.comms_mode,
            created_at=datetime.now(timezone.utc),
            synced=False,
        )
        self.offline_queue.append(packet)
        self.negotiation_trace.append(
            build_log_entry(
                agent_name="OfflineCommsQueue",
                agent_role="system",
                action="queue_compact_packet",
                level="warning",
                summary=(
                    f"Queued {packet.byte_size}B {packet_type} packet ({packet.packet_id}) "
                    f"under {self.comms_mode} mode."
                ),
                related_entity_ids=[packet.packet_id],
                payload={"comms_mode": self.comms_mode, "byte_size": packet.byte_size},
            )
        )
        return packet

    def set_comms_mode(self, new_mode: CommsMode) -> tuple[CommsMode, int]:
        """Transition comms mode and sync queued offline packets when INTERNET returns."""
        with self._lock:
            prev_mode = self.comms_mode
            self.comms_mode = new_mode
            synced_count = 0
            now = datetime.now(timezone.utc)

            if new_mode == "INTERNET":
                for idx, pkt in enumerate(self.offline_queue):
                    if not pkt.synced:
                        self.offline_queue[idx] = pkt.model_copy(
                            update={"synced": True, "synced_at": now}
                        )
                        synced_count += 1

                if synced_count > 0:
                    self.negotiation_trace.append(
                        build_log_entry(
                            agent_name="OfflineCommsQueue",
                            agent_role="system",
                            action="sync_offline_packets",
                            level="info",
                            summary=(
                                f"Connectivity restored ({prev_mode} -> INTERNET): "
                                f"synced {synced_count} queued compact packet(s)."
                            ),
                            payload={"synced_count": synced_count},
                        )
                    )
                    # Trigger a coordination pass to reconcile any queued SOS/field reports
                    self.run_dispatch_cycle()
            else:
                self.negotiation_trace.append(
                    build_log_entry(
                        agent_name="OfflineCommsQueue",
                        agent_role="system",
                        action="degrade_comms_mode",
                        level="warning",
                        summary=f"Comms mode switched: {prev_mode} -> {new_mode}.",
                        payload={"previous_mode": prev_mode, "comms_mode": new_mode},
                    )
                )

            return prev_mode, synced_count

    def run_dispatch_cycle(self) -> CoordinationCycleResult:
        """Execute one full autonomous CoordinatorAgent cycle and persist updated state."""
        with self._lock:
            approved_set = set(self.approved_dispatch_order_ids)
            # Only generate fresh inventory orders for camps without active pending/dispatched orders
            # or allow coordinator to replenish remaining deficits using current inventory.
            result = self.coordinator.run_cycle(
                weather=self.weather,
                nodes=self.nodes,
                segments=self.segments,
                hazards=self.hazards,
                teams=self.teams,
                camps=self.camps,
                inventory=self.inventory,
                existing_orders=self.orders,
                sos_alerts=self.sos_alerts,
                field_reports=self.field_reports,
                active_routes=self.active_routes,
                approved_order_ids=approved_set,
            )

            self.hazards = result.safety_result.new_or_updated_hazards
            if result.safety_result.generated_block_reports:
                existing_rep_ids = {r.id for r in self.field_reports}
                for rep in result.safety_result.generated_block_reports:
                    if rep.id not in existing_rep_ids:
                        self.field_reports.append(rep)
            self.sos_alerts = result.safety_result.updated_alerts
            existing_pin_ids = {p.id for p in self.hq_pins}
            for pin in result.safety_result.hq_pins:
                if pin.id not in existing_pin_ids:
                    self.hq_pins.append(pin)

            if result.inventory_result is not None:
                self.inventory = result.inventory_result.remaining_inventory

            self.orders = result.routing_result.updated_orders
            self.teams = result.routing_result.updated_teams
            self.active_routes = result.routing_result.active_routes
            self.hitl_pending_order_ids = result.hitl_pending_order_ids
            self.approved_dispatch_order_ids = result.approved_dispatch_order_ids
            self.network_risk = result.weather_result.network_risk
            self.last_cycle = result
            self.last_briefing = result.briefing
            self.negotiation_trace.extend(result.negotiation_trace)

            if self.comms_mode != "INTERNET":
                for order_id in result.approved_dispatch_order_ids[-3:]:
                    self.queue_compact_packet(
                        "dispatch",
                        f"DSP|{order_id}|{len(self.active_routes.get(order_id).node_path) if order_id in self.active_routes else 0}hops",
                    )

            return result

    def submit_field_report(self, report: FieldReport) -> tuple[NetworkRiskReport, list[str]]:
        """Record a 2-tap responder field report, recompute risk, and reroute if needed."""
        with self._lock:
            self.field_reports.append(report)
            self.network_risk = assess_network_risk(
                segments=self.segments,
                zones=self.nodes,
                weather=self.weather,
                hazards=self.hazards,
                field_reports=self.field_reports,
            )
            self.negotiation_trace.append(
                build_log_entry(
                    agent_name="FieldReportIngress",
                    agent_role="hazard_monitor",
                    action="submit_2tap_field_report",
                    level="warning" if report.status in ("Flooded", "Blocked") else "info",
                    summary=(
                        f"Responder {report.reporter_id} reported {report.status} on "
                        f"{report.segment_id or report.zone_id or 'GPS'}."
                    ),
                    related_entity_ids=[x for x in [report.id, report.segment_id, report.zone_id] if x],
                    payload={"status": report.status},
                )
            )
            if self.comms_mode != "INTERNET":
                self.queue_compact_packet(
                    "field_report",
                    f"RPT|{report.segment_id or report.zone_id or 'gps'}|{report.status}",
                )

            rerouted_ids: list[str] = []
            if self.orders and self.active_routes:
                routing_res = self.coordinator.routing_agent.run(
                    orders=self.orders,
                    teams=self.teams,
                    nodes=self.nodes,
                    segments=self.segments,
                    segment_risks=self.network_risk.segment_risks,
                    active_routes=self.active_routes,
                    approved_order_ids=set(self.approved_dispatch_order_ids),
                )
                self.orders = routing_res.updated_orders
                self.teams = routing_res.updated_teams
                self.active_routes = routing_res.active_routes
                rerouted_ids = routing_res.decision.rerouted_order_ids
                self.negotiation_trace.append(routing_res.log_entry)

            return self.network_risk, rerouted_ids

    def trigger_sos_or_watchdog(
        self,
        alert: SOSAlert | None = None,
        run_watchdog: bool = True,
        stall_timeout_minutes: float = 10.0,
    ):
        """Handle a manual 1-tap SOS alert and/or run the stalled-team watchdog."""
        with self._lock:
            if alert is not None:
                self.sos_alerts.append(alert)

            safety_res = self.coordinator.safety_agent.run(
                sos_alerts=self.sos_alerts if alert is not None or run_watchdog else [],
                teams=self.teams,
                orders=self.orders,
                hazards=self.hazards,
                segments=self.segments,
                stall_timeout_minutes=stall_timeout_minutes,
            )
            if alert is not None and self.comms_mode != "INTERNET":
                self.queue_compact_packet(
                    "sos",
                    safety_res.llm_output.compact_sos_packet,
                )
            self.sos_alerts = safety_res.updated_alerts
            self.teams = safety_res.updated_teams
            self.orders = safety_res.reassigned_orders
            self.hazards = safety_res.new_or_updated_hazards
            existing_rep_ids = {r.id for r in self.field_reports}
            for rep in safety_res.generated_block_reports:
                if rep.id not in existing_rep_ids:
                    self.field_reports.append(rep)
            existing_pin_ids = {p.id for p in self.hq_pins}
            for pin in safety_res.hq_pins:
                if pin.id not in existing_pin_ids:
                    self.hq_pins.append(pin)

            self.network_risk = assess_network_risk(
                segments=self.segments,
                zones=self.nodes,
                weather=self.weather,
                hazards=self.hazards,
                field_reports=self.field_reports,
            )
            self.negotiation_trace.append(safety_res.log_entry)
            return safety_res

    def approve_hitl(self, order_id: str, approver_id: str) -> ReliefOrder:
        """Approve a high-risk dispatch held by the HITL gate."""
        with self._lock:
            order = next((o for o in self.orders if o.id == order_id), None)
            if order is None:
                raise KeyError(order_id)

            now = datetime.now(timezone.utc)
            if order_id in self.hitl_pending_order_ids:
                self.hitl_pending_order_ids.remove(order_id)
            if order_id not in self.approved_dispatch_order_ids:
                self.approved_dispatch_order_ids.append(order_id)

            order.status = "dispatched"
            order.updated_at = now
            order.notes = f"HITL approved by {approver_id}."

            if order.assigned_team_id is None:
                # Assign best available team via routing agent
                routing_res = self.coordinator.routing_agent.run(
                    orders=[order],
                    teams=self.teams,
                    nodes=self.nodes,
                    segments=self.segments,
                    segment_risks=self.network_risk.segment_risks,
                    active_routes=self.active_routes,
                    approved_order_ids=set(self.approved_dispatch_order_ids),
                )
                self.teams = routing_res.updated_teams
                self.active_routes = routing_res.active_routes
                updated_order = routing_res.updated_orders[0]
                for idx, existing in enumerate(self.orders):
                    if existing.id == order_id:
                        self.orders[idx] = updated_order
                        order = updated_order
                        break
            else:
                for team in self.teams:
                    if team.id == order.assigned_team_id:
                        team.status = "en_route"
                        team.assigned_order_id = order.id
                        team.updated_at = now

            if self.last_cycle is not None:
                self.last_cycle = self.coordinator.approve_hitl_dispatch(
                    self.last_cycle, order_id=order_id, approver_id=approver_id
                )

            self.negotiation_trace.append(
                build_log_entry(
                    agent_name="HQCoordinatorAgent",
                    agent_role="coordinator",
                    action="hitl_approve",
                    level="info",
                    summary=f"HQ approver {approver_id} approved high-risk order {order_id}.",
                    related_entity_ids=[order_id, approver_id],
                    payload={"order_id": order_id, "approver_id": approver_id},
                )
            )
            return order

    def reject_hitl(self, order_id: str, approver_id: str, reason: str = "Rejected by HQ") -> ReliefOrder:
        """Reject a high-risk dispatch held by the HITL gate and release its team."""
        with self._lock:
            order = next((o for o in self.orders if o.id == order_id), None)
            if order is None:
                raise KeyError(order_id)

            now = datetime.now(timezone.utc)
            if order_id in self.hitl_pending_order_ids:
                self.hitl_pending_order_ids.remove(order_id)

            if order.assigned_team_id:
                for team in self.teams:
                    if team.id == order.assigned_team_id and team.assigned_order_id == order.id:
                        team.status = "available"
                        team.assigned_order_id = None
                        team.updated_at = now

            order.assigned_team_id = None
            order.status = "cancelled"
            order.updated_at = now
            order.notes = f"HITL rejected by {approver_id}: {reason}"

            self.negotiation_trace.append(
                build_log_entry(
                    agent_name="HQCoordinatorAgent",
                    agent_role="coordinator",
                    action="hitl_reject",
                    level="warning",
                    summary=f"HQ approver {approver_id} rejected order {order_id}: {reason}",
                    related_entity_ids=[order_id, approver_id],
                    payload={"order_id": order_id, "reason": reason},
                )
            )
            return order

    def simulate_event(self, event_type: SimEventType) -> dict[str, object]:
        """Inject a live disaster event and run autonomous coordination response."""
        with self._lock:
            now = datetime.now(timezone.utc)
            details: dict[str, object] = {"event_type": event_type}

            if event_type == "flash_flood":
                self.weather = WeatherCondition(
                    severity=84.0,
                    precipitation_mm_hr=55.0,
                    wind_speed_kmh=74.0,
                    visibility_km=1.2,
                )
                river_camp = next((n for n in self.nodes if n.id == "camp-river"), self.nodes[0])
                flood_hazard = HazardZone(
                    id=f"haz-sim-flood-{uuid4().hex[:6]}",
                    name="Simulated Flash Flood Surge",
                    status="active",
                    danger_rate=86.0,
                    center=river_camp.gps,
                    radius_km=2.0,
                    hazard_type="flood",
                    reported_at=now,
                )
                self.hazards.append(flood_hazard)
                for seg_id in ("seg-hube-campr", "seg-evacr-campr", "seg-dph-campr"):
                    if any(s.id == seg_id for s in self.segments):
                        self.field_reports.append(
                            FieldReport(
                                id=f"rep-sim-{seg_id}-{uuid4().hex[:5]}",
                                reporter_id="FloodSimulator",
                                status="Flooded",
                                segment_id=seg_id,
                                reported_at=now,
                            )
                        )
                cycle = self.run_dispatch_cycle()
                details["hazard_id"] = flood_hazard.id
                details["flagged_segments"] = cycle.weather_result.decision.flagged_segment_ids
                details["orders_routed"] = len(cycle.routing_result.dispatch_plans)

            elif event_type == "camp_surge":
                updated_camps: list[CampDemandInput] = []
                for camp in self.camps:
                    if camp.camp_id == "camp-river":
                        updated_camps.append(
                            camp.model_copy(
                                update={
                                    "rescued_headcount": camp.rescued_headcount + 180,
                                    "critical_patients": camp.critical_patients + 10,
                                    "current_water_liters": max(0.0, camp.current_water_liters - 200.0),
                                }
                            )
                        )
                    elif camp.camp_id == "camp-creek":
                        updated_camps.append(
                            camp.model_copy(
                                update={
                                    "rescued_headcount": camp.rescued_headcount + 120,
                                    "critical_patients": camp.critical_patients + 6,
                                }
                            )
                        )
                    else:
                        updated_camps.append(camp)
                self.camps = updated_camps
                cycle = self.run_dispatch_cycle()
                details["orders_created"] = (
                    len(cycle.inventory_result.relief_orders) if cycle.inventory_result else 0
                )
                details["hitl_pending"] = cycle.hitl_pending_order_ids

            elif event_type == "vehicle_sos":
                target_team = next(
                    (t for t in self.teams if t.status in ("en_route", "on_site")),
                    self.teams[0],
                )
                target_team.status = "en_route"
                target_team.updated_at = now - timedelta(minutes=30)
                sos = SOSAlert(
                    id=f"sos-sim-{uuid4().hex[:6]}",
                    reporter_id=target_team.id,
                    gps=target_team.gps,
                    severity="critical",
                    description=f"Simulated vehicle SOS & comms loss from {target_team.name}",
                    people_affected=3,
                    created_at=now,
                )
                self.sos_alerts.append(sos)
                cycle = self.run_dispatch_cycle()
                details["stalled_teams"] = cycle.safety_result.stalled_team_ids
                details["hq_pins"] = [p.id for p in cycle.safety_result.hq_pins]
                details["reassigned_orders"] = cycle.safety_result.decision.reassigned_order_ids

            elif event_type == "network_outage":
                next_mode: CommsMode = (
                    "BLE_MESH_QUEUE"
                    if self.comms_mode == "INTERNET"
                    else "FM_BROADCAST_RECEIVE_ONLY"
                )
                prev_mode, _ = self.set_comms_mode(next_mode)
                pkt = self.queue_compact_packet(
                    "heartbeat",
                    f"OUTAGE|{prev_mode}->{next_mode}|Q={len(self.offline_queue)}",
                )
                details["previous_mode"] = prev_mode
                details["comms_mode"] = next_mode
                details["queued_packet_id"] = pkt.packet_id

            self.negotiation_trace.append(
                build_log_entry(
                    agent_name="DisasterSimulator",
                    agent_role="system",
                    action=f"simulate_{event_type}",
                    level="warning",
                    summary=f"Simulated live disaster event: {event_type}.",
                    payload={k: str(v) for k, v in details.items()},
                )
            )
            return details

    def advance_dispatched_vehicles(self, step_fraction: float = 0.25) -> dict[str, object]:
        """Advance en-route rescue teams along their assigned safe RoutePlan waypoints."""
        with self._lock:
            now = datetime.now(timezone.utc)
            node_lookup = {n.id: n for n in self.nodes}
            order_lookup = {o.id: o for o in self.orders}
            advanced_teams: list[str] = []
            delivered_orders: list[str] = []

            for team in self.teams:
                if team.status != "en_route" or not team.assigned_order_id:
                    continue
                order = order_lookup.get(team.assigned_order_id)
                route = self.active_routes.get(team.assigned_order_id)
                if order is None or route is None or len(route.node_path) < 2:
                    continue

                waypoints = [
                    node_lookup[nid].gps
                    for nid in route.node_path
                    if nid in node_lookup
                ]
                if len(waypoints) < 2:
                    continue

                prev_progress = self.vehicle_progress.get(team.id, 0.0)
                new_progress = min(1.0, prev_progress + step_fraction)
                self.vehicle_progress[team.id] = new_progress

                # Interpolate along polyline segments
                num_segs = len(waypoints) - 1
                scaled = new_progress * num_segs
                seg_idx = min(num_segs - 1, int(scaled))
                local_t = scaled - seg_idx
                p0 = waypoints[seg_idx]
                p1 = waypoints[seg_idx + 1]
                team.gps = GPSCoordinate(
                    latitude=round(p0.latitude + (p1.latitude - p0.latitude) * local_t, 6),
                    longitude=round(p0.longitude + (p1.longitude - p0.longitude) * local_t, 6),
                )
                team.updated_at = now
                advanced_teams.append(team.id)

                if new_progress >= 1.0:
                    order.status = "delivered"
                    order.updated_at = now
                    order.notes = f"Delivered by {team.id} at {now.isoformat()}."
                    team.status = "available"
                    team.assigned_order_id = None
                    self.vehicle_progress.pop(team.id, None)
                    delivered_orders.append(order.id)
                    self.negotiation_trace.append(
                        build_log_entry(
                            agent_name="FleetTelemetry",
                            agent_role="routing",
                            action="complete_delivery",
                            level="info",
                            summary=f"Team {team.name} ({team.id}) completed delivery of {order.id} to {order.destination_node_id}.",
                            related_entity_ids=[team.id, order.id, order.destination_node_id],
                            payload={"progress": 1.0},
                        )
                    )

            return {
                "advanced_teams": advanced_teams,
                "delivered_orders": delivered_orders,
                "progress": dict(self.vehicle_progress),
            }
