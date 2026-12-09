"""Safety & Rescue AI agent handling 1-tap SOS alerts and stalled-team watchdog recovery."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import Field

from app.agents.base import GeminiAgentClient, build_log_entry
from app.engines.risk_engine import (
    FieldReport,
    RoadSegment,
    haversine_km,
    point_to_segment_distance_km,
)
from app.models.schemas import (
    AgentLogEntry,
    GPSCoordinate,
    HazardZone,
    ReliefOrder,
    RescueTeam,
    SOSAlert,
    StrictSchema,
    UrgencyLevel,
)

SAFETY_SYSTEM_INSTRUCTION = (
    "You are the Safety & Rescue Agent protecting field responders and supply vehicles.\n"
    "Trigger when a manual SOS is received OR when a vehicle stalls/loses heartbeat "
    "(minutes_since_ping > 10) inside a zone with danger_rate >= 60.\n"
    "Output an immediate action plan in JSON with:\n"
    "hq_alert_pin (exact GPS + danger label),\n"
    "block_zone_id (to stop other vehicles from entering),\n"
    "nearest_rescue_team_id + required rescue_vehicle_type,\n"
    "reassign_order_id (to transfer undelivered camp supplies to another unit),\n"
    "compact_sos_packet (under 100 characters for BLE Mesh / offline relay)."
)


class SafetyLLMOutput(StrictSchema):
    """Exact Interactions API structured JSON output for SafetyAgent."""

    hq_alert_pin: str = Field(..., min_length=1)
    block_zone_id: str = Field(..., min_length=1)
    nearest_rescue_team_id: str = Field(..., min_length=1)
    rescue_vehicle_type: str = Field(..., min_length=1)
    reassign_order_id: str = Field(..., min_length=1)
    compact_sos_packet: str = Field(..., min_length=1, max_length=100)


class HQIncidentPin(StrictSchema):
    """High-priority incident location pinned onto HQ command map."""

    id: str = Field(..., min_length=1)
    source_type: Literal["sos_alert", "stalled_team"]
    source_id: str = Field(..., min_length=1)
    gps: GPSCoordinate
    severity: UrgencyLevel
    reason: str = Field(..., min_length=1)
    pinned_at: datetime


class SafetyDecisionSummary(StrictSchema):
    """Operational safety summary consumed by Coordinator & HQ."""

    incident_severity: UrgencyLevel
    hq_alert_message: str = Field(..., min_length=1)
    blocked_zone_ids: list[str] = Field(default_factory=list)
    dispatched_rescue_team_ids: list[str] = Field(default_factory=list)
    reassigned_order_ids: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)


class SafetyActionResult(StrictSchema):
    """Complete output of SafetyAgent SOS and watchdog response."""

    hq_pins: list[HQIncidentPin]
    new_or_updated_hazards: list[HazardZone]
    generated_block_reports: list[FieldReport]
    updated_alerts: list[SOSAlert]
    updated_teams: list[RescueTeam]
    reassigned_orders: list[ReliefOrder]
    stalled_team_ids: list[str]
    llm_output: SafetyLLMOutput
    decision: SafetyDecisionSummary
    used_fallback: bool
    fallback_reason: str | None = None
    log_entry: AgentLogEntry


class SafetyAgent:
    """Processes 1-tap SOS alerts and runs a watchdog on stalled/unresponsive teams."""

    name = "SafetyWatchdogAgent"

    def __init__(self, llm_client: GeminiAgentClient | None = None) -> None:
        self.llm_client = llm_client or GeminiAgentClient()

    def run(
        self,
        sos_alerts: list[SOSAlert],
        teams: list[RescueTeam],
        orders: list[ReliefOrder],
        hazards: list[HazardZone],
        segments: list[RoadSegment] | None = None,
        stall_timeout_minutes: float = 10.0,
        block_radius_km: float = 1.5,
        reference_time: datetime | None = None,
    ) -> SafetyActionResult:
        """Respond to open 1-tap SOS alerts and stalled/unresponsive rescue teams."""
        now = reference_time or datetime.now(timezone.utc)
        updated_alerts = [a.model_copy(deep=True) for a in sos_alerts]
        updated_teams = [t.model_copy(deep=True) for t in teams]
        updated_orders = [o.model_copy(deep=True) for o in orders]
        updated_hazards = [h.model_copy(deep=True) for h in hazards]

        hq_pins: list[HQIncidentPin] = []
        block_reports: list[FieldReport] = []
        stalled_team_ids: list[str] = []
        dispatched_rescue_ids: list[str] = []
        reassigned_order_ids: list[str] = []
        blocked_zone_ids: list[str] = []

        stall_delta = timedelta(minutes=stall_timeout_minutes)
        stalled_teams: list[RescueTeam] = []
        for team in updated_teams:
            if team.status in ("en_route", "on_site"):
                elapsed = now - team.updated_at
                if elapsed >= stall_delta:
                    stalled_team_ids.append(team.id)
                    stalled_teams.append(team)
                    team.status = "offline"

        incidents: list[
            tuple[Literal["sos_alert", "stalled_team"], str, GPSCoordinate, UrgencyLevel, str, str | None]
        ] = []

        for alert in updated_alerts:
            if alert.status in ("open", "triaged"):
                incidents.append(
                    (
                        "sos_alert",
                        alert.id,
                        alert.gps,
                        alert.severity,
                        f"1-tap SOS alert from {alert.reporter_id}: {alert.description}",
                        alert.location_node_id,
                    )
                )

        for stalled in stalled_teams:
            incidents.append(
                (
                    "stalled_team",
                    stalled.id,
                    stalled.gps,
                    "critical",
                    f"Watchdog timeout: team {stalled.name} ({stalled.id}) unresponsive (> {stall_timeout_minutes:.0f} min).",
                    None,
                )
            )

        selected_rescue_vehicle = "4x4_high_clearance"
        for source_type, source_id, gps, severity, reason, node_id in incidents:
            hq_pins.append(
                HQIncidentPin(
                    id=f"pin-{source_id}",
                    source_type=source_type,
                    source_id=source_id,
                    gps=gps,
                    severity=severity,
                    reason=reason,
                    pinned_at=now,
                )
            )

            hazard_id = f"haz-block-{source_id}"
            blocked_zone_ids.append(hazard_id)
            if not any(h.id == hazard_id for h in updated_hazards):
                updated_hazards.append(
                    HazardZone(
                        id=hazard_id,
                        name=f"Blocked Incident Zone ({source_id})",
                        status="active",
                        danger_rate=100.0,
                        center=gps,
                        radius_km=block_radius_km,
                        hazard_type="emergency_block",
                        reported_at=now,
                    )
                )

            matched_segment = False
            for seg in segments or []:
                if point_to_segment_distance_km(gps, seg.start_gps, seg.end_gps) <= block_radius_km:
                    matched_segment = True
                    block_reports.append(
                        FieldReport(
                            id=f"rep-blk-{source_id}-{seg.id}",
                            reporter_id="SafetyWatchdog",
                            status="Blocked",
                            segment_id=seg.id,
                            zone_id=node_id,
                            gps=gps,
                            reported_at=now,
                            confidence=1.0,
                        )
                    )
            if not matched_segment:
                block_reports.append(
                    FieldReport(
                        id=f"rep-blk-{source_id}",
                        reporter_id="SafetyWatchdog",
                        status="Blocked",
                        zone_id=node_id or hazard_id,
                        gps=gps,
                        reported_at=now,
                        confidence=1.0,
                    )
                )

            rescue_team = self._nearest_available_team(
                target_gps=gps,
                teams=updated_teams,
                exclude_ids={source_id} if source_type == "stalled_team" else set(),
            )
            if rescue_team is not None:
                rescue_team.status = "en_route"
                rescue_team.updated_at = now
                dispatched_rescue_ids.append(rescue_team.id)
                selected_rescue_vehicle = rescue_team.vehicle_type

                if source_type == "sos_alert":
                    for alert in updated_alerts:
                        if alert.id == source_id:
                            alert.assigned_team_id = rescue_team.id
                            alert.status = "dispatched"

            for order in updated_orders:
                is_stranded = (
                    source_type == "stalled_team" and order.assigned_team_id == source_id
                ) or (
                    source_type == "sos_alert"
                    and order.sos_alert_id == source_id
                    and order.assigned_team_id is None
                )
                if not is_stranded or order.status in ("delivered", "cancelled"):
                    continue

                backup_team = self._nearest_available_team(
                    target_gps=gps,
                    teams=updated_teams,
                    exclude_ids={source_id},
                )
                if backup_team is not None:
                    backup_team.status = "en_route"
                    backup_team.assigned_order_id = order.id
                    backup_team.updated_at = now
                    order.assigned_team_id = backup_team.id
                    order.status = "dispatched"
                    order.notes = f"Reassigned from {source_id} to {backup_team.id} by SafetyAgent."
                else:
                    order.assigned_team_id = None
                    order.status = "pending"
                    order.notes = f"Stranded order detached from {source_id}; awaiting available team."
                order.updated_at = now
                reassigned_order_ids.append(order.id)

        def _fallback_llm() -> SafetyLLMOutput:
            return self._deterministic_llm_output(
                hq_pins=hq_pins,
                blocked_zone_ids=blocked_zone_ids,
                dispatched_rescue_ids=dispatched_rescue_ids,
                rescue_vehicle_type=selected_rescue_vehicle,
                reassigned_order_ids=reassigned_order_ids,
            )

        if not incidents:
            llm_output = _fallback_llm()
            used_fallback = True
            fallback_reason = "No active SOS alerts or stalled teams; skipped LLM call."
        else:
            compact_context = {
                "hq_pins": [p.model_dump(mode="json") for p in hq_pins],
                "stalled_team_ids": stalled_team_ids,
                "blocked_zone_ids": blocked_zone_ids,
                "dispatched_rescue_team_ids": dispatched_rescue_ids,
                "rescue_vehicle_type": selected_rescue_vehicle,
                "reassigned_order_ids": reassigned_order_ids,
            }
            prompt = (
                "Generate the immediate SOS & stalled-team safety action plan JSON:\n"
                f"{json.dumps(compact_context, indent=2)}"
            )
            llm_output, used_fallback, fallback_reason = self.llm_client.generate_structured(
                prompt=prompt,
                system_instruction=SAFETY_SYSTEM_INSTRUCTION,
                response_schema=SafetyLLMOutput,
                fallback_fn=_fallback_llm,
            )

        decision = self._deterministic_decision(
            hq_pins=hq_pins,
            blocked_zone_ids=blocked_zone_ids,
            dispatched_rescue_ids=dispatched_rescue_ids,
            reassigned_order_ids=reassigned_order_ids,
            stalled_team_ids=stalled_team_ids,
            llm_output=llm_output,
        )

        log_entry = build_log_entry(
            agent_name=self.name,
            agent_role="triage",
            action="handle_sos_and_watchdog",
            level="critical" if incidents else "info",
            summary=decision.hq_alert_message,
            related_entity_ids=(
                [p.source_id for p in hq_pins]
                + blocked_zone_ids
                + dispatched_rescue_ids
                + reassigned_order_ids
            ),
            payload={
                "incidents_detected": len(incidents),
                "stalled_teams": len(stalled_team_ids),
                "rescue_dispatched": len(dispatched_rescue_ids),
                "orders_reassigned": len(reassigned_order_ids),
                "compact_sos_packet": llm_output.compact_sos_packet,
                "used_fallback": used_fallback,
            },
        )

        return SafetyActionResult(
            hq_pins=hq_pins,
            new_or_updated_hazards=updated_hazards,
            generated_block_reports=block_reports,
            updated_alerts=updated_alerts,
            updated_teams=updated_teams,
            reassigned_orders=updated_orders,
            stalled_team_ids=stalled_team_ids,
            llm_output=llm_output,
            decision=decision,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            log_entry=log_entry,
        )

    @staticmethod
    def _nearest_available_team(
        target_gps: GPSCoordinate,
        teams: list[RescueTeam],
        exclude_ids: set[str],
    ) -> RescueTeam | None:
        """Return the closest available RescueTeam not in exclude_ids."""
        candidates = [
            t for t in teams if t.status == "available" and t.id not in exclude_ids
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda t: haversine_km(t.gps, target_gps))

    @staticmethod
    def _deterministic_llm_output(
        hq_pins: list[HQIncidentPin],
        blocked_zone_ids: list[str],
        dispatched_rescue_ids: list[str],
        rescue_vehicle_type: str,
        reassigned_order_ids: list[str],
    ) -> SafetyLLMOutput:
        """Rule-based fallback producing SafetyLLMOutput with <100-char compact_sos_packet."""
        if not hq_pins:
            return SafetyLLMOutput(
                hq_alert_pin="NOMINAL (0.0, 0.0)",
                block_zone_id="none",
                nearest_rescue_team_id="none",
                rescue_vehicle_type="none",
                reassign_order_id="none",
                compact_sos_packet="OK|0_INCIDENTS|WATCHDOG_NOMINAL",
            )
        pin = hq_pins[0]
        gps_str = f"{pin.gps.latitude:.4f},{pin.gps.longitude:.4f}"
        block_id = blocked_zone_ids[0] if blocked_zone_ids else "none"
        rescue_id = dispatched_rescue_ids[0] if dispatched_rescue_ids else "none"
        order_id = reassigned_order_ids[0] if reassigned_order_ids else "none"
        packet = f"SOS|{pin.source_id}|{gps_str}|{pin.severity.upper()}|BLK:{block_id}"[:99]
        return SafetyLLMOutput(
            hq_alert_pin=f"{gps_str} [{pin.severity.upper()}] {pin.source_id}",
            block_zone_id=block_id,
            nearest_rescue_team_id=rescue_id,
            rescue_vehicle_type=rescue_vehicle_type,
            reassign_order_id=order_id,
            compact_sos_packet=packet,
        )

    @staticmethod
    def _deterministic_decision(
        hq_pins: list[HQIncidentPin],
        blocked_zone_ids: list[str],
        dispatched_rescue_ids: list[str],
        reassigned_order_ids: list[str],
        stalled_team_ids: list[str],
        llm_output: SafetyLLMOutput,
    ) -> SafetyDecisionSummary:
        """Build operational SafetyDecisionSummary."""
        if not hq_pins:
            return SafetyDecisionSummary(
                incident_severity="low",
                hq_alert_message="Safety watchdog nominal: 0 open SOS alerts, 0 stalled teams.",
                blocked_zone_ids=[],
                dispatched_rescue_team_ids=[],
                reassigned_order_ids=[],
                recommended_actions=["Continue periodic GPS telemetry polling."],
            )

        severities = [p.severity for p in hq_pins]
        max_sev: UrgencyLevel = (
            "critical"
            if "critical" in severities
            else ("high" if "high" in severities else ("medium" if "medium" in severities else "low"))
        )

        actions = [
            f"Pinned HQ alert: {llm_output.hq_alert_pin}",
            f"Marked {len(blocked_zone_ids)} zone(s) BLOCKED (danger_rate=100).",
            f"BLE/FM compact packet: {llm_output.compact_sos_packet}",
        ]
        if dispatched_rescue_ids:
            actions.append(f"Dispatched nearest rescue team(s): {', '.join(dispatched_rescue_ids)}.")
        if reassigned_order_ids:
            actions.append(f"Reassigned stranded order(s): {', '.join(reassigned_order_ids)}.")

        message = (
            f"EMERGENCY SAFETY RESPONSE: {len(hq_pins)} incident(s) pinned ({llm_output.hq_alert_pin}); "
            f"{len(blocked_zone_ids)} zone(s) blocked, {len(dispatched_rescue_ids)} rescue unit(s) dispatched, "
            f"{len(reassigned_order_ids)} order(s) reassigned."
        )
        return SafetyDecisionSummary(
            incident_severity=max_sev,
            hq_alert_message=message,
            blocked_zone_ids=blocked_zone_ids,
            dispatched_rescue_team_ids=dispatched_rescue_ids,
            reassigned_order_ids=reassigned_order_ids,
            recommended_actions=actions,
        )
