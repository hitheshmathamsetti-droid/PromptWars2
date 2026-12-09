"""Weather & hazard intelligence AI agent with Gemini Interactions API and deterministic fallback."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import Field

from app.agents.base import GeminiAgentClient, build_log_entry
from app.engines.risk_engine import (
    FieldReport,
    NetworkRiskReport,
    RoadSegment,
    WeatherCondition,
    assess_network_risk,
)
from app.models.schemas import (
    AgentLogEntry,
    HazardZone,
    LocationNode,
    StrictSchema,
    UrgencyLevel,
)

WEATHER_SYSTEM_INSTRUCTION = (
    "You are the Weather & Hazard Intelligence Agent for an emergency relief platform.\n"
    "Given live weather data, historical disaster zones, active hazard zones, and 2-tap responder "
    'field reports ("Flooded", "Blocked", "Safe"), calculate a danger_rate (0 to 100) for each '
    "road segment or zone.\n"
    "Classify severity as SAFE (0-39), CAUTION (40-74), or HIGH_DANGER (75-100).\n"
    "Return ONLY valid JSON with: zone_id, danger_rate, severity, blocked_roads (list), "
    "and reason (1 short sentence)."
)

WeatherSeverityClass = Literal["SAFE", "CAUTION", "HIGH_DANGER"]


class WeatherLLMOutput(StrictSchema):
    """Exact Interactions API structured JSON output for WeatherAgent."""

    zone_id: str = Field(..., min_length=1)
    danger_rate: float = Field(..., ge=0.0, le=100.0)
    severity: WeatherSeverityClass
    blocked_roads: list[str] = Field(default_factory=list)
    reason: str = Field(..., min_length=1)


class WeatherAssessmentDecision(StrictSchema):
    """Aggregated network weather and hazard flags consumed by Coordinator & Routing."""

    flagged_zone_ids: list[str] = Field(default_factory=list)
    flagged_segment_ids: list[str] = Field(default_factory=list)
    recommended_danger_threshold: float = Field(default=70.0, ge=0.0, le=100.0)
    overall_alert_level: UrgencyLevel
    advisory_summary: str = Field(..., min_length=1)
    zone_recommendations: list[str] = Field(default_factory=list)


class WeatherMonitorResult(StrictSchema):
    """Complete output of WeatherAgent including deterministic NetworkRiskReport."""

    network_risk: NetworkRiskReport
    llm_output: WeatherLLMOutput
    decision: WeatherAssessmentDecision
    used_fallback: bool
    fallback_reason: str | None = None
    log_entry: AgentLogEntry


def classify_weather_severity(danger_rate: float) -> WeatherSeverityClass:
    """Classify 0-100 danger_rate into SAFE (0-39), CAUTION (40-74), or HIGH_DANGER (75-100)."""
    if danger_rate >= 75.0:
        return "HIGH_DANGER"
    if danger_rate >= 40.0:
        return "CAUTION"
    return "SAFE"


class WeatherAgent:
    """Monitors live weather, hazard zones, and 2-tap field reports to flag danger."""

    name = "WeatherMonitorAgent"

    def __init__(self, llm_client: GeminiAgentClient | None = None) -> None:
        self.llm_client = llm_client or GeminiAgentClient()

    def run(
        self,
        weather: WeatherCondition,
        hazards: list[HazardZone],
        segments: list[RoadSegment],
        zones: list[LocationNode | HazardZone],
        field_reports: list[FieldReport] | None = None,
        high_danger_threshold: float = 65.0,
    ) -> WeatherMonitorResult:
        """Evaluate network danger rates and produce structured high-danger zone flags."""
        network_risk = assess_network_risk(
            segments=segments,
            zones=zones,
            weather=weather,
            hazards=hazards,
            field_reports=field_reports,
        )

        def _fallback_llm() -> WeatherLLMOutput:
            return self._deterministic_llm_output(weather=weather, network_risk=network_risk)

        compact_context = {
            "weather": weather.model_dump(),
            "zone_risks": [
                {
                    "zone_id": r.target_id,
                    "danger_rate": r.danger_rate,
                    "dominant_factor": r.dominant_factor,
                    "is_blocked": r.is_blocked,
                    "is_flooded": r.is_flooded,
                }
                for r in network_risk.zone_risks.values()
            ],
            "segment_risks": [
                {
                    "segment_id": r.target_id,
                    "danger_rate": r.danger_rate,
                    "dominant_factor": r.dominant_factor,
                    "is_blocked": r.is_blocked,
                    "is_flooded": r.is_flooded,
                }
                for r in network_risk.segment_risks.values()
            ],
            "field_reports": [
                {"segment_id": f.segment_id, "zone_id": f.zone_id, "status": f.status}
                for f in (field_reports or [])
            ],
        }
        prompt = (
            "Evaluate the following live weather, hazard zones, and 2-tap field reports:\n"
            f"{json.dumps(compact_context, indent=2)}"
        )

        llm_output, used_fallback, fallback_reason = self.llm_client.generate_structured(
            prompt=prompt,
            system_instruction=WEATHER_SYSTEM_INSTRUCTION,
            response_schema=WeatherLLMOutput,
            fallback_fn=_fallback_llm,
        )

        decision = self._build_decision(
            weather=weather,
            network_risk=network_risk,
            llm_output=llm_output,
            high_danger_threshold=high_danger_threshold,
        )

        level = "warning" if decision.flagged_zone_ids or decision.flagged_segment_ids else "info"
        if decision.overall_alert_level == "critical":
            level = "critical"

        log_entry = build_log_entry(
            agent_name=self.name,
            agent_role="hazard_monitor",
            action="assess_weather_and_hazards",
            level=level,
            summary=decision.advisory_summary,
            related_entity_ids=decision.flagged_zone_ids + decision.flagged_segment_ids,
            payload={
                "weather_severity": weather.severity,
                "peak_zone_id": llm_output.zone_id,
                "peak_danger_rate": llm_output.danger_rate,
                "severity_class": llm_output.severity,
                "flagged_zone_count": len(decision.flagged_zone_ids),
                "flagged_segment_count": len(decision.flagged_segment_ids),
                "used_fallback": used_fallback,
            },
        )

        return WeatherMonitorResult(
            network_risk=network_risk,
            llm_output=llm_output,
            decision=decision,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            log_entry=log_entry,
        )

    @staticmethod
    def _deterministic_llm_output(
        weather: WeatherCondition,
        network_risk: NetworkRiskReport,
    ) -> WeatherLLMOutput:
        """Rule-based fallback producing WeatherLLMOutput."""
        zone_risks = list(network_risk.zone_risks.values())
        if zone_risks:
            peak_zone = max(zone_risks, key=lambda r: r.danger_rate)
            zone_id = peak_zone.target_id
            danger_rate = peak_zone.danger_rate
            dominant = peak_zone.dominant_factor
        else:
            zone_id = "network-all"
            danger_rate = weather.severity
            dominant = "weather"

        blocked_roads = sorted(
            r.target_id
            for r in network_risk.segment_risks.values()
            if r.is_blocked or r.danger_rate >= 90.0
        )
        severity = classify_weather_severity(danger_rate)
        reason = (
            f"Zone {zone_id} classified {severity} ({danger_rate:.1f}/100) driven by {dominant} "
            f"with {len(blocked_roads)} blocked road segment(s)."
        )
        return WeatherLLMOutput(
            zone_id=zone_id,
            danger_rate=round(danger_rate, 2),
            severity=severity,
            blocked_roads=blocked_roads,
            reason=reason,
        )

    @staticmethod
    def _build_decision(
        weather: WeatherCondition,
        network_risk: NetworkRiskReport,
        llm_output: WeatherLLMOutput,
        high_danger_threshold: float,
    ) -> WeatherAssessmentDecision:
        """Merge deterministic risk flags with the structured WeatherLLMOutput."""
        flagged_zones = sorted(
            {
                r.target_id
                for r in network_risk.zone_risks.values()
                if r.danger_rate >= high_danger_threshold or r.is_blocked or r.is_flooded
            }
            | ({llm_output.zone_id} if llm_output.severity == "HIGH_DANGER" else set())
        )
        flagged_segments = sorted(
            {
                r.target_id
                for r in network_risk.segment_risks.values()
                if r.danger_rate >= high_danger_threshold or r.is_blocked or r.is_flooded
            }
            | set(llm_output.blocked_roads)
        )

        all_rates = [
            r.danger_rate
            for r in (
                list(network_risk.zone_risks.values())
                + list(network_risk.segment_risks.values())
            )
        ]
        max_danger = max(all_rates) if all_rates else llm_output.danger_rate

        if max_danger >= 85.0:
            alert_level: UrgencyLevel = "critical"
        elif max_danger >= 65.0:
            alert_level = "high"
        elif max_danger >= 40.0:
            alert_level = "medium"
        else:
            alert_level = "low"

        recommendations = [
            f"Zone {zid}: danger_rate={network_risk.zone_risks[zid].danger_rate}; restrict unescorted entry."
            for zid in flagged_zones
            if zid in network_risk.zone_risks
        ]
        for sid in flagged_segments:
            if sid in network_risk.segment_risks:
                risk = network_risk.segment_risks[sid]
                tag = "BLOCKED" if risk.is_blocked else ("FLOODED" if risk.is_flooded else "HIGH RISK")
                recommendations.append(f"Segment {sid}: {tag} (danger_rate={risk.danger_rate}).")

        summary = (
            f"{llm_output.reason} Flagged {len(flagged_zones)} zone(s) and "
            f"{len(flagged_segments)} segment(s) (severity={llm_output.severity})."
        )
        recommended_threshold = 60.0 if weather.severity >= 70.0 else 70.0
        return WeatherAssessmentDecision(
            flagged_zone_ids=flagged_zones,
            flagged_segment_ids=flagged_segments,
            recommended_danger_threshold=recommended_threshold,
            overall_alert_level=alert_level,
            advisory_summary=summary,
            zone_recommendations=recommendations,
        )
