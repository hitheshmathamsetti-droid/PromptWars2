"""HTTP client wrapper connecting the Streamlit Command Center to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv(override=False)

DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


class CommandCenterAPIClient:
    """Typed requests client for FastAPI endpoints with role header propagation."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_BASE_URL,
        role: str = "HQ_COMMANDER",
        role_secret: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.role = role
        load_dotenv(override=False)
        self.role_secret = (
            role_secret
            if role_secret is not None
            else os.getenv("APP_ROLE_SECRET", "").strip()
        )
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        headers = {"X-Role": self.role}
        if self.role_secret:
            headers["X-Role-Secret"] = self.role_secret
        return headers

    def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(
                method=method,
                url=url,
                headers=self._headers(),
                json=json_body,
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise BackendAPIError(503, f"Backend unreachable at {url}: {exc}") from exc

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise BackendAPIError(response.status_code, str(detail))

        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def get_state(self) -> dict[str, Any]:
        return self._request("GET", "/state")

    def reset_scenario(self) -> dict[str, Any]:
        return self._request("POST", "/reset")

    def run_dispatch_cycle(self) -> dict[str, Any]:
        return self._request("POST", "/dispatch/cycle")

    def submit_field_report(
        self,
        reporter_id: str,
        status: str,
        segment_id: str | None = None,
        zone_id: str | None = None,
        gps: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"reporter_id": reporter_id, "status": status}
        if segment_id:
            payload["segment_id"] = segment_id
        if zone_id:
            payload["zone_id"] = zone_id
        if gps is not None:
            payload["gps"] = {"latitude": float(gps[0]), "longitude": float(gps[1])}
        return self._request("POST", "/reports/field", json_body=payload)

    def tick_vehicle_movement(self, step_fraction: float = 0.25) -> dict[str, Any]:
        return self._request(
            "POST",
            "/vehicles/tick",
            json_body={"step_fraction": step_fraction},
        )

    def trigger_sos(
        self,
        reporter_id: str,
        latitude: float,
        longitude: float,
        description: str,
        location_node_id: str | None = None,
        severity: str = "critical",
        people_affected: int = 1,
        run_watchdog: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "reporter_id": reporter_id,
            "gps": {"latitude": latitude, "longitude": longitude},
            "location_node_id": location_node_id,
            "severity": severity,
            "description": description,
            "people_affected": people_affected,
            "run_watchdog": run_watchdog,
        }
        return self._request("POST", "/sos/trigger", json_body=payload)

    def run_watchdog(self, stall_timeout_minutes: float = 15.0) -> dict[str, Any]:
        return self._request(
            "POST",
            "/sos/watchdog",
            json_body={"stall_timeout_minutes": stall_timeout_minutes},
        )

    def approve_hitl(self, order_id: str, approver_id: str, reason: str = "Approved at HQ") -> dict[str, Any]:
        return self._request(
            "POST",
            f"/hitl/{order_id}/approve",
            json_body={"approver_id": approver_id, "reason": reason},
        )

    def reject_hitl(self, order_id: str, approver_id: str, reason: str = "Rejected at HQ") -> dict[str, Any]:
        return self._request(
            "POST",
            f"/hitl/{order_id}/reject",
            json_body={"approver_id": approver_id, "reason": reason},
        )

    def simulate_event(self, event_type: str) -> dict[str, Any]:
        return self._request("POST", f"/simulate/{event_type}")

    def get_comms_status(self) -> dict[str, Any]:
        return self._request("GET", "/comms/status")

    def set_comms_mode(self, mode: str) -> dict[str, Any]:
        return self._request("POST", "/comms/mode", json_body={"mode": mode})

    def send_assistant_command(self, command: str) -> dict[str, Any]:
        return self._request("POST", "/assistant/command", json_body={"command": command})
