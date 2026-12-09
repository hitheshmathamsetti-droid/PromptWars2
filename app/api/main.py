"""FastAPI backend for the AI-powered emergency response and supply chain platform."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import Field

from app.agents.base import build_log_entry
from app.api.state import (
    CommsMode,
    CompactCommsPacket,
    PlatformStateSnapshot,
    PlatformStore,
    SimEventType,
    SlidingWindowRateLimiter,
)
from app.engines.risk_engine import FieldReport, FieldReportStatus, NetworkRiskReport
from app.models.schemas import (
    AgentLogEntry,
    GPSCoordinate,
    ReliefOrder,
    SOSAlert,
    StrictSchema,
    SupplyItem,
    UrgencyLevel,
)

load_dotenv(override=False)

RoleType = Literal["HQ_COMMANDER", "FIELD_RESPONDER", "SUPPLIER"]
VALID_ROLES: set[str] = {"HQ_COMMANDER", "FIELD_RESPONDER", "SUPPLIER"}

AssistantActionType = Literal[
    "run_dispatch_cycle",
    "trigger_sos",
    "run_watchdog",
    "submit_field_report",
    "approve_hitl",
    "reject_hitl",
    "simulate_event",
    "set_comms_mode",
    "query_status",
]


class FieldReportRequest(StrictSchema):
    """2-tap responder field report submission payload."""

    reporter_id: str = Field(..., min_length=1)
    status: FieldReportStatus
    segment_id: str | None = None
    zone_id: str | None = None
    gps: GPSCoordinate | None = None
    confidence: float = Field(default=1.0, gt=0.0, le=1.0)


class SOSTriggerRequest(StrictSchema):
    """Manual 1-tap SOS alert payload."""

    reporter_id: str = Field(..., min_length=1)
    gps: GPSCoordinate
    location_node_id: str | None = None
    severity: UrgencyLevel = "critical"
    description: str = Field(..., min_length=1)
    people_affected: int = Field(default=1, ge=0)
    run_watchdog: bool = True


class WatchdogRequest(StrictSchema):
    """Optional configuration for stalled-team watchdog check."""

    stall_timeout_minutes: float = Field(default=10.0, gt=0.0)


class VehicleTickRequest(StrictSchema):
    """Step fraction for advancing dispatched vehicles along their active routes."""

    step_fraction: float = Field(default=0.25, gt=0.0, le=1.0)


class HITLDecisionRequest(StrictSchema):
    """Payload for approving or rejecting a high-risk dispatch."""

    approver_id: str = Field(..., min_length=1)
    reason: str = Field(default="Operator decision", min_length=1)


class CommsModeRequest(StrictSchema):
    """Target offline-first communications mode."""

    mode: CommsMode


class CommsStatusResponse(StrictSchema):
    """Current comms mode and queued offline packets."""

    comms_mode: CommsMode
    unsynced_count: int
    total_packets: int
    offline_queue: list[CompactCommsPacket]


class AssistantCommandRequest(StrictSchema):
    """Natural-language command for the action-oriented AI Assistant."""

    command: str = Field(..., min_length=1)


class AssistantActionPlan(StrictSchema):
    """Structured coordinator action translated from natural language."""

    action: AssistantActionType
    target_id: str | None = None
    report_status: FieldReportStatus | None = None
    sim_event: SimEventType | None = None
    comms_mode: CommsMode | None = None
    severity: UrgencyLevel | None = None
    rationale: str = Field(..., min_length=1)


class AssistantCommandResponse(StrictSchema):
    """Response from executing an assistant-translated coordinator action."""

    action_plan: AssistantActionPlan
    executed: bool
    message: str
    used_fallback: bool
    result: dict[str, Any] = Field(default_factory=dict)
    log_entry: AgentLogEntry


class FieldReportResponse(StrictSchema):
    """Response after recording a 2-tap field report."""

    report: FieldReport
    rerouted_order_ids: list[str]
    network_risk: NetworkRiskReport


class HITLDecisionResponse(StrictSchema):
    """Response after HITL approve or reject."""

    order: ReliefOrder
    hitl_pending_order_ids: list[str]


class SimulatorResponse(StrictSchema):
    """Response from Live Disaster Simulator endpoint."""

    event_type: SimEventType
    details: dict[str, Any]
    comms_mode: CommsMode
    hitl_pending_order_ids: list[str]


def create_app(
    store: PlatformStore | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title="Emergency Response & Supply Chain Coordination API",
        version="1.0.0",
    )
    api_router = APIRouter()
    application.state.store = store or PlatformStore()
    application.state.rate_limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=15, window_seconds=60
    )

    def _get_store(request: Request) -> PlatformStore:
        return request.app.state.store

    def _get_limiter(request: Request) -> SlidingWindowRateLimiter:
        return request.app.state.rate_limiter

    def _verify_role(allowed_roles: set[str]):
        def _dependency(
            x_role: str | None = Header(default=None, alias="X-Role"),
            x_role_secret: str | None = Header(default=None, alias="X-Role-Secret"),
        ) -> RoleType:
            if not x_role:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Missing X-Role header.",
                )
            normalized_role = x_role.strip().upper()
            if normalized_role not in VALID_ROLES:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Invalid role '{x_role}'. Allowed: {sorted(VALID_ROLES)}.",
                )

            load_dotenv(override=False)
            expected_secret = os.getenv("APP_ROLE_SECRET", "").strip()
            if expected_secret:
                if not x_role_secret or x_role_secret.strip() != expected_secret:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Invalid or missing X-Role-Secret header.",
                    )

            if normalized_role not in allowed_roles:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Role {normalized_role} is not permitted for this operation.",
                )
            return normalized_role  # type: ignore[return-value]

        return _dependency

    def _enforce_rate_limit(bucket: str, request: Request, role: RoleType) -> None:
        limiter = _get_limiter(request)
        client_host = request.client.host if request.client else "local"
        allowed, retry_after = limiter.check_and_record(f"{bucket}:{role}:{client_host}")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded for {bucket}. Retry after {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

    @api_router.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api_router.get("/state", response_model=PlatformStateSnapshot)
    def get_state(
        request: Request,
        _role: RoleType = Depends(_verify_role(VALID_ROLES)),
    ) -> PlatformStateSnapshot:
        return _get_store(request).snapshot()

    @api_router.post("/reset", response_model=PlatformStateSnapshot)
    def reset_state(
        request: Request,
        _role: RoleType = Depends(_verify_role({"HQ_COMMANDER"})),
    ) -> PlatformStateSnapshot:
        current_store = _get_store(request)
        current_store.reset()
        return current_store.snapshot()

    @api_router.post("/dispatch/cycle")
    @api_router.post("/dispatch")
    def run_dispatch_cycle(
        request: Request,
        role: RoleType = Depends(_verify_role({"HQ_COMMANDER"})),
    ) -> dict[str, Any]:
        _enforce_rate_limit("dispatch_cycle", request, role)
        current_store = _get_store(request)
        cycle = current_store.run_dispatch_cycle()
        return {
            "comms_mode": current_store.comms_mode,
            "briefing": cycle.briefing.model_dump(mode="json"),
            "llm_output": cycle.llm_output.model_dump(mode="json"),
            "hitl_pending_order_ids": cycle.hitl_pending_order_ids,
            "approved_dispatch_order_ids": cycle.approved_dispatch_order_ids,
            "orders_count": len(cycle.routing_result.updated_orders),
            "trace_entries_added": len(cycle.negotiation_trace),
        }

    @api_router.post("/reports/field", response_model=FieldReportResponse)
    def submit_field_report(
        payload: FieldReportRequest,
        request: Request,
        _role: RoleType = Depends(_verify_role({"HQ_COMMANDER", "FIELD_RESPONDER"})),
    ) -> FieldReportResponse:
        if payload.segment_id is None and payload.zone_id is None and payload.gps is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Field report must include segment_id, zone_id, or gps.",
            )
        report = FieldReport(
            id=f"rep-{uuid4().hex[:8]}",
            reporter_id=payload.reporter_id,
            status=payload.status,
            segment_id=payload.segment_id,
            zone_id=payload.zone_id,
            gps=payload.gps,
            confidence=payload.confidence,
        )
        network_risk, rerouted_ids = _get_store(request).submit_field_report(report)
        return FieldReportResponse(
            report=report,
            rerouted_order_ids=rerouted_ids,
            network_risk=network_risk,
        )

    @api_router.post("/sos/trigger")
    @api_router.post("/sos")
    def trigger_sos(
        payload: SOSTriggerRequest,
        request: Request,
        role: RoleType = Depends(_verify_role({"HQ_COMMANDER", "FIELD_RESPONDER"})),
    ) -> dict[str, Any]:
        _enforce_rate_limit("sos_trigger", request, role)
        alert = SOSAlert(
            id=f"sos-{uuid4().hex[:8]}",
            reporter_id=payload.reporter_id,
            gps=payload.gps,
            location_node_id=payload.location_node_id,
            severity=payload.severity,
            description=payload.description,
            people_affected=payload.people_affected,
        )
        safety_res = _get_store(request).trigger_sos_or_watchdog(
            alert=alert, run_watchdog=payload.run_watchdog
        )
        return {
            "alert_id": alert.id,
            "comms_mode": _get_store(request).comms_mode,
            "hq_pins": [p.model_dump(mode="json") for p in safety_res.hq_pins],
            "stalled_team_ids": safety_res.stalled_team_ids,
            "decision": safety_res.decision.model_dump(mode="json"),
        }

    @api_router.post("/sos/watchdog")
    def run_sos_watchdog(
        payload: WatchdogRequest,
        request: Request,
        role: RoleType = Depends(_verify_role({"HQ_COMMANDER", "FIELD_RESPONDER"})),
    ) -> dict[str, Any]:
        _enforce_rate_limit("sos_watchdog", request, role)
        safety_res = _get_store(request).trigger_sos_or_watchdog(
            alert=None,
            run_watchdog=True,
            stall_timeout_minutes=payload.stall_timeout_minutes,
        )
        return {
            "stalled_team_ids": safety_res.stalled_team_ids,
            "hq_pins": [p.model_dump(mode="json") for p in safety_res.hq_pins],
            "decision": safety_res.decision.model_dump(mode="json"),
        }

    @api_router.post("/hitl/{order_id}/approve", response_model=HITLDecisionResponse)
    def approve_hitl(
        order_id: str,
        payload: HITLDecisionRequest,
        request: Request,
        _role: RoleType = Depends(_verify_role({"HQ_COMMANDER"})),
    ) -> HITLDecisionResponse:
        current_store = _get_store(request)
        try:
            order = current_store.approve_hitl(order_id=order_id, approver_id=payload.approver_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Order '{order_id}' not found.",
            ) from exc
        return HITLDecisionResponse(
            order=order,
            hitl_pending_order_ids=list(current_store.hitl_pending_order_ids),
        )

    @api_router.post("/hitl/{order_id}/reject", response_model=HITLDecisionResponse)
    def reject_hitl(
        order_id: str,
        payload: HITLDecisionRequest,
        request: Request,
        _role: RoleType = Depends(_verify_role({"HQ_COMMANDER"})),
    ) -> HITLDecisionResponse:
        current_store = _get_store(request)
        try:
            order = current_store.reject_hitl(
                order_id=order_id,
                approver_id=payload.approver_id,
                reason=payload.reason,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Order '{order_id}' not found.",
            ) from exc
        return HITLDecisionResponse(
            order=order,
            hitl_pending_order_ids=list(current_store.hitl_pending_order_ids),
        )

    @api_router.post("/inventory/restock")
    def restock_inventory(
        item: SupplyItem,
        request: Request,
        role: RoleType = Depends(_verify_role({"HQ_COMMANDER", "SUPPLIER"})),
    ) -> dict[str, Any]:
        current_store = _get_store(request)
        if not item.location_node_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="SupplyItem must specify location_node_id for restocking.",
            )
        with current_store._lock:
            existing = next((i for i in current_store.inventory if i.id == item.id), None)
            if existing is not None:
                existing.quantity += item.quantity
                existing.ready_to_deliver = item.ready_to_deliver
            else:
                current_store.inventory.append(item)
            current_store.negotiation_trace.append(
                build_log_entry(
                    agent_name="SupplierPortal",
                    agent_role="inventory",
                    action="restock_inventory",
                    summary=f"{role} restocked {item.quantity} {item.unit} of {item.name} at {item.location_node_id}.",
                    related_entity_ids=[item.id, item.location_node_id],
                    payload={"quantity": item.quantity},
                )
            )
        return {"status": "restocked", "item_id": item.id, "total_inventory_items": len(current_store.inventory)}

    @api_router.post("/simulate/{event_type}", response_model=SimulatorResponse)
    def simulate_disaster_event(
        event_type: SimEventType,
        request: Request,
        _role: RoleType = Depends(_verify_role({"HQ_COMMANDER"})),
    ) -> SimulatorResponse:
        current_store = _get_store(request)
        details = current_store.simulate_event(event_type)
        return SimulatorResponse(
            event_type=event_type,
            details=details,
            comms_mode=current_store.comms_mode,
            hitl_pending_order_ids=list(current_store.hitl_pending_order_ids),
        )

    @api_router.post("/vehicles/tick")
    def tick_vehicle_movement(
        payload: VehicleTickRequest,
        request: Request,
        _role: RoleType = Depends(_verify_role({"HQ_COMMANDER", "FIELD_RESPONDER"})),
    ) -> dict[str, Any]:
        return _get_store(request).advance_dispatched_vehicles(
            step_fraction=payload.step_fraction
        )

    @api_router.get("/comms/status", response_model=CommsStatusResponse)
    def get_comms_status(
        request: Request,
        _role: RoleType = Depends(_verify_role(VALID_ROLES)),
    ) -> CommsStatusResponse:
        current_store = _get_store(request)
        queue = list(current_store.offline_queue)
        return CommsStatusResponse(
            comms_mode=current_store.comms_mode,
            unsynced_count=sum(1 for pkt in queue if not pkt.synced),
            total_packets=len(queue),
            offline_queue=queue,
        )

    @api_router.post("/comms/mode")
    def set_comms_mode(
        payload: CommsModeRequest,
        request: Request,
        _role: RoleType = Depends(_verify_role({"HQ_COMMANDER"})),
    ) -> dict[str, Any]:
        current_store = _get_store(request)
        prev_mode, synced_count = current_store.set_comms_mode(payload.mode)
        return {
            "previous_mode": prev_mode,
            "comms_mode": current_store.comms_mode,
            "synced_packets": synced_count,
            "pending_unsynced": sum(1 for p in current_store.offline_queue if not p.synced),
        }

    @api_router.post("/assistant/command", response_model=AssistantCommandResponse)
    @api_router.post("/assistant", response_model=AssistantCommandResponse)
    def assistant_command(
        payload: AssistantCommandRequest,
        request: Request,
        role: RoleType = Depends(_verify_role(VALID_ROLES)),
    ) -> AssistantCommandResponse:
        current_store = _get_store(request)
        snap = current_store.snapshot()
        context = {
            "comms_mode": snap.comms_mode,
            "hitl_pending_order_ids": snap.hitl_pending_order_ids,
            "segment_ids": [s.id for s in snap.segments],
            "camp_ids": [c.camp_id for c in snap.camps],
            "order_ids": [o.id for o in snap.orders],
        }
        prompt = (
            f"Caller role: {role}\n"
            f"Live context: {json.dumps(context)}\n"
            f"Natural language command: {payload.command}"
        )
        system_instruction = (
            "You translate natural language emergency command requests into a single structured "
            "coordinator action JSON. Choose exact IDs from Live context when referenced."
        )

        action_plan, used_fallback, _ = current_store.llm_client.generate_structured(
            prompt=prompt,
            system_instruction=system_instruction,
            response_schema=AssistantActionPlan,
            fallback_fn=lambda: _deterministic_translate_command(payload.command, snap),
        )

        # Enforce role authorization on translated action
        hq_only_actions = {"run_dispatch_cycle", "approve_hitl", "reject_hitl", "simulate_event", "set_comms_mode"}
        if action_plan.action in hq_only_actions and role != "HQ_COMMANDER":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role {role} cannot execute translated action '{action_plan.action}'.",
            )
        if action_plan.action in {"trigger_sos", "run_watchdog", "submit_field_report"} and role == "SUPPLIER":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role {role} cannot execute field/SOS action '{action_plan.action}'.",
            )

        executed, message, result_data = _execute_assistant_action(
            store=current_store,
            plan=action_plan,
            actor_role=role,
            raw_command=payload.command,
        )
        log_entry = build_log_entry(
            agent_name="AIAssistant",
            agent_role="coordinator",
            action=f"assistant_{action_plan.action}",
            level="info" if executed else "warning",
            summary=message,
            related_entity_ids=[action_plan.target_id] if action_plan.target_id else [],
            payload={"used_fallback": used_fallback, "role": role},
        )
        current_store.negotiation_trace.append(log_entry)

        return AssistantCommandResponse(
            action_plan=action_plan,
            executed=executed,
            message=message,
            used_fallback=used_fallback,
            result=result_data,
            log_entry=log_entry,
        )

    application.include_router(api_router)
    application.include_router(api_router, prefix="/api")

    @application.get("/api")
    def api_root() -> dict[str, str]:
        return {"status": "ok", "docs": "/docs"}

    @application.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    return application


def _deterministic_translate_command(
    command: str,
    snap: PlatformStateSnapshot,
) -> AssistantActionPlan:
    """Rule-based fallback translating natural language into an AssistantActionPlan."""
    text = command.strip()
    lower = text.lower()

    # Match explicit entity IDs mentioned in text
    order_match = re.search(r"\b(ord-[a-z0-9-]+)\b", lower)
    seg_match = re.search(r"\b(seg-[a-z0-9-]+)\b", lower)
    camp_match = re.search(r"\b(camp-[a-z0-9-]+)\b", lower)

    if "approve" in lower:
        target = order_match.group(1) if order_match else (snap.hitl_pending_order_ids[0] if snap.hitl_pending_order_ids else None)
        return AssistantActionPlan(
            action="approve_hitl",
            target_id=target,
            rationale="Matched HITL approval intent from natural language command.",
        )

    if "reject" in lower or "deny" in lower:
        target = order_match.group(1) if order_match else (snap.hitl_pending_order_ids[0] if snap.hitl_pending_order_ids else None)
        return AssistantActionPlan(
            action="reject_hitl",
            target_id=target,
            rationale="Matched HITL rejection intent from natural language command.",
        )

    if "simulate" in lower or "flash flood" in lower or "camp surge" in lower or "network outage" in lower or "vehicle sos" in lower:
        sim_event: SimEventType = "flash_flood"
        if "surge" in lower:
            sim_event = "camp_surge"
        elif "vehicle" in lower:
            sim_event = "vehicle_sos"
        elif "outage" in lower or "network" in lower:
            sim_event = "network_outage"
        return AssistantActionPlan(
            action="simulate_event",
            sim_event=sim_event,
            rationale=f"Matched disaster simulation trigger for {sim_event}.",
        )

    if "ble" in lower or "mesh" in lower or "fm" in lower or "offline" in lower or "internet" in lower or "comms" in lower:
        mode: CommsMode = "INTERNET"
        if "fm" in lower or "receive" in lower:
            mode = "FM_BROADCAST_RECEIVE_ONLY"
        elif "ble" in lower or "mesh" in lower or "offline" in lower:
            mode = "BLE_MESH_QUEUE"
        return AssistantActionPlan(
            action="set_comms_mode",
            comms_mode=mode,
            rationale=f"Matched comms mode switch to {mode}.",
        )

    if "flooded" in lower or "blocked" in lower or "safe" in lower:
        rep_status: FieldReportStatus = "Flooded" if "flooded" in lower else ("Blocked" if "blocked" in lower else "Safe")
        target_seg = seg_match.group(1) if seg_match else (snap.segments[0].id if snap.segments else None)
        return AssistantActionPlan(
            action="submit_field_report",
            target_id=target_seg,
            report_status=rep_status,
            rationale=f"Matched 2-tap field report status '{rep_status}' on {target_seg}.",
        )

    if "watchdog" in lower or "stalled" in lower or "unresponsive" in lower:
        return AssistantActionPlan(
            action="run_watchdog",
            rationale="Matched stalled-team safety watchdog check.",
        )

    if "sos" in lower or "distress" in lower or "emergency" in lower:
        target_camp = camp_match.group(1) if camp_match else (snap.camps[0].camp_id if snap.camps else None)
        return AssistantActionPlan(
            action="trigger_sos",
            target_id=target_camp,
            severity="critical",
            rationale=f"Matched SOS distress trigger near {target_camp}.",
        )

    if "dispatch" in lower or "coordinate" in lower or "cycle" in lower or "reroute" in lower or "send supplies" in lower:
        return AssistantActionPlan(
            action="run_dispatch_cycle",
            rationale="Matched autonomous coordinator dispatch cycle request.",
        )

    return AssistantActionPlan(
        action="query_status",
        rationale="Defaulted to live operational status summary.",
    )


def _execute_assistant_action(
    store: PlatformStore,
    plan: AssistantActionPlan,
    actor_role: RoleType,
    raw_command: str,
) -> tuple[bool, str, dict[str, Any]]:
    """Execute the translated AssistantActionPlan against the PlatformStore."""
    if plan.action == "run_dispatch_cycle":
        cycle = store.run_dispatch_cycle()
        return (
            True,
            cycle.briefing.executive_summary,
            {
                "hitl_pending_order_ids": cycle.hitl_pending_order_ids,
                "dispatched_order_ids": cycle.approved_dispatch_order_ids,
            },
        )

    if plan.action == "approve_hitl":
        if not plan.target_id:
            return False, "No HITL pending order ID specified or queued.", {}
        try:
            order = store.approve_hitl(plan.target_id, approver_id=actor_role)
            return True, f"Approved high-risk dispatch {order.id}.", {"order_id": order.id, "status": order.status}
        except KeyError:
            return False, f"Order '{plan.target_id}' not found.", {}

    if plan.action == "reject_hitl":
        if not plan.target_id:
            return False, "No HITL pending order ID specified or queued.", {}
        try:
            order = store.reject_hitl(plan.target_id, approver_id=actor_role, reason=raw_command)
            return True, f"Rejected high-risk dispatch {order.id}.", {"order_id": order.id, "status": order.status}
        except KeyError:
            return False, f"Order '{plan.target_id}' not found.", {}

    if plan.action == "submit_field_report":
        seg_id = plan.target_id or (store.segments[0].id if store.segments else None)
        report = FieldReport(
            id=f"rep-ai-{uuid4().hex[:6]}",
            reporter_id=f"AI-{actor_role}",
            status=plan.report_status or "Blocked",
            segment_id=seg_id,
        )
        _, rerouted = store.submit_field_report(report)
        return (
            True,
            f"Recorded {report.status} report on {seg_id}; rerouted {len(rerouted)} order(s).",
            {"report_id": report.id, "rerouted_order_ids": rerouted},
        )

    if plan.action == "trigger_sos":
        node = next((n for n in store.nodes if n.id == plan.target_id), store.nodes[0])
        alert = SOSAlert(
            id=f"sos-ai-{uuid4().hex[:6]}",
            reporter_id=f"AI-{actor_role}",
            gps=node.gps,
            location_node_id=node.id,
            severity=plan.severity or "critical",
            description=raw_command,
        )
        res = store.trigger_sos_or_watchdog(alert=alert, run_watchdog=True)
        return (
            True,
            res.decision.hq_alert_message,
            {"alert_id": alert.id, "hq_pins": len(res.hq_pins)},
        )

    if plan.action == "run_watchdog":
        res = store.trigger_sos_or_watchdog(alert=None, run_watchdog=True)
        return (
            True,
            res.decision.hq_alert_message,
            {"stalled_team_ids": res.stalled_team_ids},
        )

    if plan.action == "simulate_event":
        ev = plan.sim_event or "flash_flood"
        details = store.simulate_event(ev)
        return True, f"Simulated {ev}.", details

    if plan.action == "set_comms_mode":
        mode = plan.comms_mode or "BLE_MESH_QUEUE"
        prev, synced = store.set_comms_mode(mode)
        return (
            True,
            f"Switched comms mode {prev} -> {mode} (synced {synced} packet(s)).",
            {"previous_mode": prev, "comms_mode": mode, "synced_packets": synced},
        )

    snap = store.snapshot()
    return (
        True,
        (
            f"Status: comms={snap.comms_mode}, camps={len(snap.camps)}, "
            f"orders={len(snap.orders)}, hitl_pending={len(snap.hitl_pending_order_ids)}, "
            f"hq_pins={len(snap.hq_pins)}."
        ),
        {
            "comms_mode": snap.comms_mode,
            "orders": len(snap.orders),
            "hitl_pending": snap.hitl_pending_order_ids,
        },
    )


app = create_app()
